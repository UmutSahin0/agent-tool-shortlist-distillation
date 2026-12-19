"""Terminalden canlı test: bir soru yaz, bütün kollar aynı soruyu çözsün, sonuçları yan yana gör.

Her soru şu kollarda ayrı ayrı çalışıyor:
    A_full          LLM 54 aracın hepsini görüyor
    A_full_cached   aynısı, prompt caching açık (sadece Anthropic)
    B_bm25_top9     BM25'in seçtiği 9 araç
    C_e5_top9       e5 benzerliğinin seçtiği 9 araç
    D_cb_top9       CatBoost'un seçtiği 9 araç
    E_cb_adaptive   CatBoost, emin olduğu kadar araç (3-54)

İki tür soru var:
  * Serbest soru: Ne yazarsan. Doğru cevabı bilmediğim için başarıyı ölçemiyorum.
    Onun yerine her kolun vardığı son durumu tam kataloğun (A_full) son durumuyla
    karşılaştırıyorum. Sorular simülasyondaki "dünya"ya göre sorulmalı, ':dunya'
    komutu orada hangi müşteri, sipariş, dosya vb. olduğunu gösteriyor.
  * Hazır görev (':gorev <id>' veya ':rastgele'): Veri setindeki bir görev. Doğru
    son durum bilindiği için gerçek başarı ölçülüyor.

Kullanım:
    uv run python scripts/live_benchmark.py                                   # Claude Haiku (.env'deki anahtarla)
    uv run python scripts/live_benchmark.py --backend ollama --ollama-model qwen3:4b-instruct
    uv run python scripts/live_benchmark.py --kollar A_full,D_cb_top9         # sadece iki kol

Her çalıştırma results/live/ altına jsonl olarak kaydediliyor.

Yazar: Umut Şahin
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# run.py import edilince .env okunuyor ve config yükleniyor, ikisini de oradan alıyorum.
from run import CFG  # noqa: E402
from src.agent import run_episode  # noqa: E402
from src.benchmark import load_variant, make_arms, schema_token_counts, summarize_e2e  # noqa: E402
from src.environment import SimEnv, state_signature  # noqa: E402
from src.features import E5Embedder, FeatureExtractor  # noqa: E402
from src.schemas import Task  # noqa: E402

DEFAULT_ARMS = ["A_full", "A_full_cached", "B_bm25_top9", "C_e5_top9", "D_cb_top9", "E_cb_adaptive"]
FREE = "serbest"


def load_tasks() -> dict[str, Task]:
    tasks = {}
    for split in ("train", "val", "test"):
        for line in (ROOT / "data" / f"tasks_{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = Task(**json.loads(line))
                tasks[t.task_id] = t
    return tasks


def make_backend(args):
    if args.backend == "ollama":
        from src.local_llm import OllamaBackend
        return OllamaBackend(args.ollama_model)
    from src.local_llm import AnthropicBackend
    if not AnthropicBackend.available():
        sys.exit("ANTHROPIC_API_KEY bulunamadı. tool-shortlist-distillation/.env dosyasına ekle "
                 "ya da --backend ollama ile lokal model kullan.")
    c = CFG["llm"]
    return AnthropicBackend(c["model"], c["max_tokens"], c["effort"], c["disable_thinking"])


def free_task(question: str, world: Task) -> Task:
    """Serbest soruyu bir görev gibi paketliyorum.

    Beklenen son durumu bilmediğim için yerine başlangıç durumunu koyuyorum.
    run_episode'un hesapladığı 'success' bu yüzden anlamsız, kullanmıyorum.
    """
    return Task(task_id=FREE, template_family=FREE, domain=world.domain, difficulty="easy", split="test",
                instruction=question, initial_state=world.initial_state, gold_sequence=[],
                expected_final_state=world.initial_state, required_reads=[])


def final_state(task: Task, ep: dict) -> str:
    """Simülatör deterministik. Başarılı çağrıları baştan oynatınca kolun vardığı son durumu elde ediyorum.

    state_signature okunan kayıtları (reads) dikkate almıyor. "Profili göster" gibi
    sadece okuma yapan sorularda hiçbir şey çağırmayan kol da "aynı" görünmesin diye
    okunan kayıtları da imzaya ekliyorum.
    """
    env = SimEnv(task.initial_state)
    for e in ep["executed"]:
        if e["ok"]:
            env.call(e["tool"], e["arguments"])
    reads = sorted({tuple(r) for r in env.state.get("reads", [])})
    return state_signature(env.state) + json.dumps(reads, ensure_ascii=False)


WHY_TR = {"final state differs from expected": "son durum yanlış", "missing required reads": "eksik okuma"}


def why_tr(why: str) -> str:
    return next((v for k, v in WHY_TR.items() if why.startswith(k)), why)


def show_world(world: Task) -> None:
    s = world.initial_state
    print(f"\nDünya: {world.task_id} görevinin başlangıç durumu")
    print("  Müşteriler :", ", ".join(c["email"] for c in s["customers"].values()))
    print("  Siparişler :", ", ".join(f"{oid} ({o['status']})" for oid, o in s["orders"].items()))
    print("  Ürünler    :", ", ".join(p["name"] for p in s["products"].values()))
    print("  Mailler    :", ", ".join(f"'{e['subject']}' ({e['from']})" for e in list(s["emails"].values())[:6]))
    print("  Etkinlikler:", ", ".join(f"{e['title']} {e['date']}" for e in list(s["events"].values())[:6]))
    print("  Dosyalar   :", ", ".join(s["files"].keys()))
    print("  Notlar     :", ", ".join(n["title"] for n in s["notes"].values()))
    print("  Şarkılar   :", ", ".join(f"{x['title']} - {x['artist']}" for x in list(s["songs"].values())[:6]))
    print("  Hava       :", ", ".join(s["weather"].keys()))
    print()


def fmt(v, spec: str, empty: str = "-") -> str:
    return empty if v is None else format(v, spec)


def print_table(task: Task, eps: list[dict], summary: list[dict], backend: str) -> None:
    gold = task.task_id != FREE
    ref = next((e for e in eps if e["arm"] == "A_full"), None)
    ref_state = final_state(task, ref) if ref else None

    print("\nKolların çağırdığı araçlar:")
    for e in eps:
        seq = " -> ".join(x["tool"] + ("" if x["ok"] else "(hata)") for x in e["executed"]) or "(hiç araç çağırmadı)"
        print(f"  {e['arm']:<26} {seq}  [{e['status']}]")

    head = ["kol", "başarı" if gold else "A_full ile aynı", "adım", "liste", "girdi tok", "LLM sn", "liste ms",
            "toplam sn", "maliyet $"]
    w = [24, 24, 5, 6, 10, 7, 9, 10, 10]
    print("\n" + " ".join(h.ljust(x) for h, x in zip(head, w)))
    print(" ".join("-" * x for x in w))
    for e, s in zip(eps, summary):
        if gold:
            res = "evet" if e["success"] else f"hayır, {why_tr(e['why'])}"
        elif e["arm"] == "A_full":
            res = "(referans)"
        else:
            res = "evet" if ref_state is not None and final_state(task, e) == ref_state else "hayır"
        llm_s = sum(x for c in e["calls"] for x in c["llm_latency_ms"]) / 1000
        tok = s["input_tokens"] + s["cache_read_tokens"] + s["cache_write_tokens"]
        cells = [e["arm"], res, str(e["n_tool_steps"]), fmt(s["mean_shortlist_size"], ".0f"), str(tok),
                 f"{llm_s:.1f}", fmt(s["shortlist_p50_ms"], ".1f"), f"{e['total_ms'] / 1000:.1f}",
                 "0" if backend == "ollama" else f"{s['cost_usd']:.5f}"]
        print(" ".join(c[:x].ljust(x) for c, x in zip(cells, w)))
    if not gold:
        print("\nNot: Serbest soruda doğru cevap bilinmiyor. 'A_full ile aynı' sütunu, kolun simülasyonu "
              "tam katalogla aynı son duruma getirip getirmediğini gösteriyor.")
    print()


def print_session(session: list[dict], backend: str) -> None:
    """Oturumda çalışan bütün hazır görevlerin kol bazında toplu sonucu."""
    if not session:
        print("Henüz hazır görev çalışmadı. ':gorev <id>' veya ':rastgele' ile başla.\n")
        return
    prices = ({k: 0.0 for k in ("price_input", "price_output", "price_cache_read", "price_cache_write")}
              if backend == "ollama" else CFG["llm"])
    n = len({e["task_id"] + str(e.get("run", "")) for e in session})
    print(f"\nOturum özeti: {n} hazır görev")
    head = ["kol", "başarı", "ort. adım", "ort. liste", "girdi tok/çağrı", "LLM p50 ms", "toplam $", "$/başarı"]
    w = [24, 12, 10, 11, 16, 11, 10, 10]
    print(" ".join(h.ljust(x) for h, x in zip(head, w)))
    print(" ".join("-" * x for x in w))
    for s in summarize_e2e(session, prices):
        ok = round(s["success_rate"] * s["n_tasks"])
        cells = [s["arm"], f"{ok}/{s['n_tasks']} %{s['success_rate'] * 100:.0f}", f"{s['mean_tool_steps']:.1f}",
                 fmt(s["mean_shortlist_size"], ".1f"), f"{s['mean_input_tokens_per_call']:.0f}",
                 fmt(s["llm_p50_ms"], ".0f"), f"{s['cost_usd']:.4f}", fmt(s["cost_per_success_usd"], ".5f")]
        print(" ".join(c[:x].ljust(x) for c, x in zip(cells, w)))
    print("\nNot: Birkaç görevle bu oranlar çok oynak. 20 görevde 1 görev 5 puan ediyor.\n")


HELP = """Komutlar:
  <soru>           serbest soru, bütün kollarda çalışır
  :gorev <id>      veri setinden bir görev (ör. :gorev ecom_cancel_refund-0)
  :rastgele        test setinden rastgele bir görev
  :ozet            bu oturumdaki hazır görevlerin kol bazında toplu sonucu
  :dunya [id]      serbest sorular için dünyayı göster veya değiştir
  :kollar a,b,c    çalışacak kolları değiştir
  :yardim          bu mesaj
  :q               çıkış
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Canlı benchmark: terminalden soru sor, bütün kollar çözsün.")
    ap.add_argument("--backend", choices=["anthropic", "ollama"], default="anthropic")
    ap.add_argument("--ollama-model", default="qwen3:4b-instruct")
    ap.add_argument("--model", default="full/oracle", help="CatBoost modeli: results altındaki kosu/varyant")
    ap.add_argument("--kollar", default=None, help="virgülle ayrılmış kol listesi")
    ap.add_argument("--dunya", default=None, help="serbest sorular için dünya olarak kullanılacak görev id'si")
    args = ap.parse_args()

    run, variant = args.model.split("/")
    out = ROOT / "results" / run
    if not (out / f"model_{variant}.cbm").exists():
        sys.exit(f"results/{run}/model_{variant}.cbm yok. Önce modeli eğit: uv run python run.py full --offline-only")

    tasks = load_tasks()
    test_ids = [k for k, t in tasks.items() if t.split == "test"]
    world = tasks[args.dunya] if args.dunya else tasks[test_ids[0]]

    print("e5 ve CatBoost yükleniyor...")
    emb = E5Embedder(CFG["embedder"])
    variants = {variant: load_variant(variant, out, emb, tasks)}
    base_fx = FeatureExtractor(emb, None)
    all_arms = make_arms(base_fx, variants, CFG["arms"])
    extractors = [base_fx] + [v[0] for v in variants.values()]

    # Kol adlarında varyant da yazıyor (D_cb_top9[oracle]). Kullanıcı kısa adı yazabilsin.
    def pick(names: list[str]) -> dict:
        chosen = {}
        for n in names:
            for full, arm in all_arms.items():
                if full == n or full.split("[")[0] == n:
                    chosen[full] = arm
        return chosen

    wanted = args.kollar.split(",") if args.kollar else DEFAULT_ARMS
    if args.backend == "ollama":
        wanted = [a for a in wanted if a != "A_full_cached"]  # Ollama'da prompt caching yok
    arms = pick(wanted)

    llm = make_backend(args)
    st_file = ROOT / "results" / "small" / "schema_tokens.json"
    schema_tokens = (json.loads(st_file.read_text(encoding="utf-8"))["tokens"] if st_file.exists()
                     else schema_token_counts(None)[0])
    prices = ({k: 0.0 for k in ("price_input", "price_output", "price_cache_read", "price_cache_write")}
              if args.backend == "ollama" else CFG["llm"])

    log_dir = ROOT / "results" / "live"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    name = args.ollama_model if args.backend == "ollama" else CFG["llm"]["model"]
    print(f"\nLLM: {name} | CatBoost: {args.model} | Kollar: {', '.join(arms)}")
    print(f"Kayıt: {log_path.relative_to(ROOT).as_posix()}")
    print(HELP)
    show_world(world)

    session: list[dict] = []  # sadece hazır görevler, başarıları ölçülebildiği için
    run_no = 0
    while True:
        try:
            line = input("soru> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in (":q", ":quit", ":cikis"):
            break
        if line == ":yardim":
            print(HELP)
            continue
        if line == ":ozet":
            print_session(session, args.backend)
            continue
        if line.startswith(":dunya"):
            parts = line.split()
            if len(parts) > 1:
                if parts[1] not in tasks:
                    print(f"'{parts[1]}' diye bir görev yok.")
                    continue
                world = tasks[parts[1]]
            show_world(world)
            continue
        if line.startswith(":kollar"):
            new = pick(line.split(maxsplit=1)[1].split(",")) if len(line.split()) > 1 else {}
            if new:
                arms = new
            print("Kollar:", ", ".join(arms), "| Seçenekler:", ", ".join(all_arms))
            continue
        if line.startswith(":gorev"):
            parts = line.split()
            if len(parts) < 2 or parts[1] not in tasks:
                print("Kullanım: :gorev <id>  (id'ler dataset/tool_shortlist_dataset.xlsx -> Gorevler sayfasında)")
                continue
            task = tasks[parts[1]]
        elif line == ":rastgele":
            task = tasks[random.choice(test_ids)]
        elif line.startswith(":"):
            print("Bilinmeyen komut. ':yardim' yaz.")
            continue
        else:
            task = free_task(line, world)

        if task.task_id != FREE:
            print(f"\nGörev {task.task_id}: {task.instruction}")
            print(f"Doğru dizi: {' -> '.join(g.tool for g in task.gold_sequence)}")

        # Cümlenin e5 vektörü ve BM25 skorları görev başına bir kez hesaplanıp cache'leniyor.
        # Bunu kollardan önce yapıyorum, yoksa ilk çalışan kol bu maliyeti tek başına üstlenir.
        t0 = time.perf_counter()
        for fx in extractors:
            fx.task_context(task.instruction)
        print(f"  cümle hazırlığı (e5 + BM25, görev başına bir kez): {(time.perf_counter() - t0) * 1000:.0f} ms")

        eps = []
        for arm_name, (shortlister, cache, native) in arms.items():
            print(f"  {arm_name} çalışıyor...", end="", flush=True)
            t0 = time.perf_counter()
            ep = run_episode(task, llm, shortlister, schema_tokens, cache_system=cache, native=native,
                             max_steps=CFG["max_tool_steps"])
            ep["arm"] = arm_name
            eps.append(ep)
            print(f" {time.perf_counter() - t0:.1f} sn")

        summary = summarize_e2e(eps, prices)
        print_table(task, eps, summary, args.backend)
        if task.task_id != FREE:
            run_no += 1
            for e in eps:
                e["run"] = run_no  # aynı görev iki kez sorulursa ayrı sayılsın
            session.extend(eps)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "question": task.instruction,
                                 "task_id": task.task_id, "world": world.task_id, "llm": name,
                                 "episodes": eps, "summary": summary}, ensure_ascii=False, default=str) + "\n")


if __name__ == "__main__":
    main()
