"""Deney verisini tek bir Excel dosyasına döker.

Parquet ve JSONL dosyalarını açıp bakmak herkes için kolay değil. Bu script
görevleri, araç kataloğunu, CatBoost'un eğitildiği satırları ve test setindeki
BM25 / e5 / CatBoost karşılaştırmasını tek bir .xlsx dosyasında topluyor.

Çalıştırmadan önce deneyin koşmuş olması gerekiyor, çünkü modeller ve eğitim
satırları results/ altından okunuyor:

    uv sync --extra export
    uv run python run.py experiment-small        # results/small
    uv run python run.py full --offline-only     # results/full (LLM gerektirmez)
    uv run python scripts/export_excel.py

Yazar: Umut Şahin
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import load_variant  # noqa: E402
from src.environment import CATALOG  # noqa: E402
from src.features import E5Embedder  # noqa: E402
from src.schemas import Task  # noqa: E402
from src.train_catboost import eval_rows  # noqa: E402


def load_tasks(path: Path) -> list[Task]:
    return [Task(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# Excel'de okuyan kişi sütun adından ne olduğunu anlayabilsin diye her
# özelliğin kısa bir açıklamasını tutuyorum. "Oku_Beni" sayfasına yazılıyor.
COLUMN_DOCS = {
    "dp": "Karar noktası. 'gorev_id#adim' biçiminde. Aynı dp'ye ait satırlar aynı soruya verilen aday cevaplar.",
    "task_id": "Görevin kimliği.",
    "family": "Görevin şablon ailesi. Train/val/test ayrımı bu sütuna göre yapıldı.",
    "talimat": "Kullanıcının agent'a verdiği cümle.",
    "tool": "Bu satırda değerlendirilen aday araç.",
    "label": "1 = bu adımda gerçekten kullanılan araç, 0 = kullanılmayan aday.",
    "e5_cos": "Talimat ile araç açıklaması arasındaki e5 anlam benzerliği (cosine).",
    "e5_rank": "Aracın 54 araç içinde e5 benzerliğine göre sırası (1 = en benzer).",
    "bm25": "Talimat ile araç açıklaması arasındaki BM25 kelime eşleşme skoru.",
    "bm25_norm": "BM25 skorunun o talimattaki en yüksek skora bölünmüş hali.",
    "bm25_rank": "Aracın BM25'e göre sırası (1 = en yüksek skor).",
    "domain_match": "Talimatın tahmin edilen domain'i ile aracın domain'i aynı mı.",
    "tool_domain_score": "Aracın domain'inin talimata ne kadar yakın olduğu (e5 ile).",
    "step": "Agent'ın kaçıncı adımda olduğu (0'dan başlar).",
    "tool_used_before": "Bu araç bu görevde daha önce çağrıldı mı.",
    "tool_use_count": "Bu araç bu görevde kaç kez çağrıldı.",
    "trans_prob": "Eğitim verisinde önceki araçtan sonra bu aracın gelme olasılığı.",
    "trans_count": "Bu geçişin eğitim verisinde kaç kez görüldüğü.",
    "arg_hint_frac": "Aracın zorunlu argümanlarından kaçının talimatta ipucu var (e-posta, sipariş no, tarih...).",
    "n_required_args": "Aracın zorunlu argüman sayısı.",
    "precond_ok": "Aracın ön koşulları şu an sağlanıyor mu (ör. müşteri bulunmuş mu).",
    "n_preconds": "Aracın ön koşul sayısı.",
    "desc_len": "Araç açıklamasının karakter uzunluğu.",
    "task_len": "Talimatın karakter uzunluğu.",
    "is_write": "Araç bir şeyi değiştiriyor mu (1) yoksa sadece okuyor mu (0).",
    "knn_usage_rate": "Benzer eğitim görevlerinde bu aracın kullanılma oranı.",
    "knn_next_rate": "Benzer eğitim görevlerinde önceki araçtan sonra bu aracın gelme oranı.",
    "task_domain": "Talimatın tahmin edilen domain'i (e5 ile).",
    "tool_domain": "Aracın domain'i.",
    "prev_tool": "Bir önceki adımda çağrılan araç. İlk adımda <START>.",
    "prev2_tools": "Son iki araç, '|' ile birleştirilmiş.",
    "tool_category": "domain:read veya domain:write.",
    "split": "train / val / test.",
    "source": "llm = Claude Haiku'nun başarılı izlerinden, oracle = görevin doğru dizisinden.",
}


def tasks_sheet(tasks: list[Task]) -> pd.DataFrame:
    return pd.DataFrame([{
        "task_id": t.task_id,
        "family": t.template_family,
        "domain": t.domain,
        "zorluk": t.difficulty,
        "split": t.split,
        "talimat": t.instruction,
        "dogru_arac_dizisi": " -> ".join(g.tool for g in t.gold_sequence),
        "adim_sayisi": len(t.gold_sequence),
        "dogru_argumanlar": json.dumps([g.arguments for g in t.gold_sequence], ensure_ascii=False),
    } for t in tasks])


def catalog_sheet() -> pd.DataFrame:
    return pd.DataFrame([{
        "arac": t.name,
        "domain": t.domain,
        "tur": t.kind,
        "aciklama": t.description,
        "zorunlu_argumanlar": ", ".join(t.required_args),
        "on_kosullar": ", ".join(t.preconditions),
        "urettigi_bilgi": ", ".join(t.produces),
    } for t in CATALOG])


def training_sheet(path: Path, by_id: dict[str, Task]) -> pd.DataFrame:
    df = pd.read_parquet(path)
    # Satırı okuyan kişi talimatı görmek için başka sayfaya gitmesin.
    df.insert(0, "talimat", df["task_id"].map(lambda i: by_id[i].instruction))
    front = ["dp", "task_id", "family", "talimat", "step", "tool", "label"]
    return df[front + [c for c in df.columns if c not in front]]


def comparison_sheet(test: list[Task], variants: dict[str, tuple]) -> pd.DataFrame:
    """Test setindeki her karar noktasında doğru aracın BM25, e5 ve CatBoost'taki sırası.

    BM25 ve e5 sıraları modelden bağımsız. CatBoost'un özelliklerinden bazıları
    (trans_prob, knn_*) eğitim verisinden hesaplandığı için her model kendi
    FeatureExtractor'ı ile ayrı skorlanıyor.
    """
    out = None
    for name, (fx, ranker, _cal, _policy) in variants.items():
        df = eval_rows(test, fx, "test")
        df["cb"] = ranker.predict_raw(df)
        df["cb_rank"] = df.groupby("dp")["cb"].rank(ascending=False, method="first").astype(int)
        cb_top = df[df.cb_rank == 1].set_index("dp")["tool"]
        gold = df[df.label == 1].set_index("dp")
        if out is None:
            bm_top = df[df.bm25_rank == 1].set_index("dp")["tool"]
            out = pd.DataFrame({
                "task_id": gold["task_id"],
                "adim": gold["step"],
                "onceki_arac": gold["prev_tool"],
                "dogru_arac": gold["tool"],
                "bm25_sirasi": gold["bm25_rank"].astype(int),
                "e5_sirasi": gold["e5_rank"].astype(int),
                "bm25_ilk_tahmin": bm_top,
            })
        out[f"catboost_{name}_sirasi"] = gold["cb_rank"]
        out[f"catboost_{name}_ilk_tahmin"] = cb_top

    by_id = {t.task_id: t for t in test}
    out.insert(1, "talimat", out["task_id"].map(lambda i: by_id[i].instruction))
    main = f"catboost_{next(iter(variants))}_sirasi"

    # Her satıra okunabilir bir etiket koyuyorum. Asıl merak ettiğim durum
    # "BM25 doğru aracı ilk 9'a bile sokamadı ama CatBoost soktu".
    def durum(r) -> str:
        bm_in, cb_in = r.bm25_sirasi <= 9, r[main] <= 9
        if not bm_in and cb_in:
            return "BM25 kaçırdı, CatBoost yakaladı"
        if bm_in and not cb_in:
            return "CatBoost kaçırdı, BM25 yakaladı"
        if not bm_in and not cb_in:
            return "İkisi de kaçırdı"
        return "İkisi de ilk 9'da"

    out["durum_ilk9"] = out.apply(durum, axis=1)
    return out.reset_index().rename(columns={"dp": "karar_noktasi"})


def results_sheet(results: Path) -> pd.DataFrame:
    """Offline ve uçtan uca sonuçları tek tabloda toplar. Değerler summary.json'dan okunuyor."""
    rows = []
    for mode in ("full", "small"):
        p = results / mode / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        for method, m in s.get("offline", {}).items():
            rows.append({"olcum": "offline siralama", "kosu": mode, "yontem": method,
                         "karar_sayisi": m.get("n_decisions"), "recall@3": m.get("recall@3"),
                         "recall@9": m.get("recall@9"), "mrr": m.get("mrr"), "top1": m.get("top1")})
        for method, m in s.get("llm_offline", {}).items():
            rows.append({"olcum": "LLM araç seçimi", "kosu": mode, "yontem": method,
                         "karar_sayisi": m.get("n_decisions"), "top1": m.get("tool_top1"),
                         "llm_p50_ms": m.get("latency_p50_ms"), "maliyet_usd": m.get("cost_usd")})
        for e in s.get("e2e", []):
            rows.append({"olcum": "uçtan uca agent", "kosu": mode, "yontem": e["arm"],
                         "gorev_sayisi": e["n_tasks"], "basari": e["success_rate"],
                         "liste_boyu": e["mean_shortlist_size"], "sema_token_cagri": e["mean_schema_tokens"],
                         "maliyet_usd": e["cost_usd"], "basari_basina_usd": e["cost_per_success_usd"],
                         "llm_p50_ms": e["llm_p50_ms"]})

    # Lokal modeller (Ollama üzerinden Qwen3) ayrı klasörlerde duruyor:
    # results/small/local_<model>/summary.json. API maliyeti yok, onun yerine
    # görev süresi ve GPU enerjisi asıl merak ettiğim şey.
    for p in sorted(results.glob("*/local_*/summary.json")):
        # Adında INVALID geçen klasörler geçersiz sayılan koşular. Örneğin qwen3:4b
        # etiketi düşünen bir varyant çıktı ve JSON'a hiç ulaşamadı.
        if "INVALID" in p.parent.name:
            continue
        s = json.loads(p.read_text(encoding="utf-8"))
        kosu = f"{p.parent.parent.name} / {s.get('model', p.parent.name)}"
        for method, m in s.get("llm_offline", {}).items():
            rows.append({"olcum": "LLM araç seçimi (lokal)", "kosu": kosu, "yontem": method,
                         "karar_sayisi": m.get("n_decisions"), "top1": m.get("tool_top1"),
                         "llm_p50_ms": m.get("latency_p50_ms")})
        for e in s.get("e2e", []):
            rows.append({"olcum": "uçtan uca agent (lokal)", "kosu": kosu, "yontem": e["arm"],
                         "gorev_sayisi": e.get("n_tasks"), "basari": e.get("success_rate"),
                         "liste_boyu": e.get("mean_shortlist_size"),
                         "girdi_token_cagri": e.get("mean_input_tokens_per_call"),
                         "llm_p50_ms": e.get("llm_p50_ms"), "gorev_suresi_s": e.get("task_time_mean_s"),
                         "enerji_wh_gorev": e.get("energy_wh_per_task")})
    return pd.DataFrame(rows)


def readme_sheet(sheets: dict[str, str]) -> pd.DataFrame:
    rows = [{"bolum": "sayfa", "ad": k, "aciklama": v} for k, v in sheets.items()]
    rows += [{"bolum": "sütun", "ad": k, "aciklama": v} for k, v in COLUMN_DOCS.items()]
    return pd.DataFrame(rows)


def autosize(ws, max_width: int = 70) -> None:
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
        ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), max_width)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "dataset" / "tool_shortlist_dataset.xlsx")
    args = ap.parse_args()

    data = ROOT / "data"
    train, val, test = (load_tasks(data / f"tasks_{s}.jsonl") for s in ("train", "val", "test"))
    by_id = {t.task_id: t for t in train + val + test}

    print("e5 modeli yükleniyor...")
    emb = E5Embedder()
    variants = {}
    if (args.results / "small" / "model_llm.cbm").exists():
        variants["llm"] = load_variant("llm", args.results / "small", emb, by_id)
    if (args.results / "full" / "model_oracle.cbm").exists():
        variants["oracle"] = load_variant("oracle", args.results / "full", emb, by_id)
    if not variants:
        sys.exit("results/ altında eğitilmiş model yok. Önce deneyi çalıştırın (README'ye bakın).")

    sheets: dict[str, tuple[str, pd.DataFrame]] = {
        "Gorevler": ("300 görevin tamamı: talimat, doğru araç dizisi ve argümanlar.", tasks_sheet(train + val + test)),
        "Arac_Katalogu": ("54 aracın açıklaması, argümanları ve ön koşulları.", catalog_sheet()),
    }
    llm_rows = args.results / "small" / "training_rows_llm.parquet"
    if llm_rows.exists():
        sheets["Egitim_LLM"] = ("CatBoost eğitim satırları. Claude Haiku'nun 60 train görevinden başardığı 55 görevin izleri.",
                                training_sheet(llm_rows, by_id))
    oracle_rows = args.results / "full" / "training_rows_oracle.parquet"
    if oracle_rows.exists():
        sheets["Egitim_Oracle"] = ("CatBoost eğitim satırları. 200 train görevinin doğru dizilerinden.",
                                   training_sheet(oracle_rows, by_id))
    sheets["Test_Karsilastirma"] = ("50 test görevindeki 100 karar noktasında doğru aracın BM25, e5 ve CatBoost sırası.",
                                    comparison_sheet(test, variants))
    sheets["Sonuclar"] = ("Offline sıralama, LLM ile araç seçimi ve uçtan uca agent sonuçları (summary.json).",
                          results_sheet(args.results))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        readme_sheet({k: v[0] for k, v in sheets.items()}).to_excel(xw, sheet_name="Oku_Beni", index=False)
        for name, (_desc, df) in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
        for ws in xw.book.worksheets:
            autosize(ws)

    cmp = sheets["Test_Karsilastirma"][1]
    # Tam yol yerine proje köküne göre göreli yol yazıyorum, loglarda kimsenin
    # bilgisayar yolu görünmesin.
    try:
        shown = args.out.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        shown = args.out.name
    print(f"Yazıldı: {shown}")
    print(cmp["durum_ilk9"].value_counts().to_string())


if __name__ == "__main__":
    main()
