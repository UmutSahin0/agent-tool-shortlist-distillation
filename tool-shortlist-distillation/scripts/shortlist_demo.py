"""Eğitilmiş CatBoost modeline kendi cümlenizi verip kısa listeyi görün.

Sisteme verilen input üç parçadan oluşuyor:
  1. talimat     : kullanıcının cümlesi
  2. onceki      : bu görevde şimdiye kadar başarıyla çağrılan araçlar (sırayla)
  3. bilgiler    : şu ana kadar elde edilen bilgi türleri (customer, order, ...)

BM25, e5 benzerliği, ön koşul kontrolü gibi özellikleri siz hesaplamıyorsunuz.
FeatureExtractor bunları talimattan ve araç kataloğundan kendisi çıkarıyor.

Örnekler:
    uv run python scripts/shortlist_demo.py "ayse.yilmaz@example.com musterisinin 4521 numarali siparisini iptal et"
    uv run python scripts/shortlist_demo.py "ayse.yilmaz@example.com musterisinin 4521 numarali siparisini iptal et" \
        --onceki find_customer get_order

Yazar: Umut Şahin
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.benchmark import load_variant  # noqa: E402
from src.environment import TOOLS  # noqa: E402
from src.features import E5Embedder  # noqa: E402
from src.schemas import Task  # noqa: E402
from src.shortlist import CatBoostShortlister  # noqa: E402


def infer_kinds(prefix: list[str]) -> set[str]:
    """Önceki araçlardan hangi bilgilerin elde edildiğini tahmin eder.

    Simülatörde bu bilgi ortamın kendisinden geliyor (env.fact_kinds()). Gerçek
    bir sistemde araç sonuçlarına bakıp sizin tutmanız gerekir. Burada kolaylık
    olsun diye kataloğun 'produces' alanını kullanıyorum: find_customer başarıyla
    çalıştıysa artık elde 'customer' var demektir.
    """
    kinds: set[str] = set()
    for name in prefix:
        kinds.update(TOOLS[name].produces)
    return kinds


def main() -> None:
    ap = argparse.ArgumentParser(description="CatBoost tool shortlist demosu")
    ap.add_argument("talimat")
    ap.add_argument("--onceki", nargs="*", default=[], help="önceki adımlarda çağrılan araçlar")
    ap.add_argument("--bilgiler", nargs="*", default=None,
                    help="elde edilen bilgi türleri; verilmezse önceki araçlardan tahmin edilir")
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--model", default="full/oracle",
                    help="results altındaki 'kosu/varyant', ör. full/oracle veya small/llm")
    args = ap.parse_args()

    unknown = [t for t in args.onceki if t not in TOOLS]
    if unknown:
        sys.exit(f"Katalogda olmayan araç: {unknown}")

    run, variant = args.model.split("/")
    out = ROOT / "results" / run
    if not (out / f"model_{variant}.cbm").exists():
        sys.exit(f"{out / f'model_{variant}.cbm'} yok. Önce deneyi çalıştırın (README'ye bakın).")

    # load_variant, CatBoost'un geçiş olasılıklarını ve kNN özelliklerini yeniden
    # kurmak için eğitimde kullanılan görevlere ihtiyaç duyuyor.
    tasks = {}
    for split in ("train", "val", "test"):
        for line in (ROOT / "data" / f"tasks_{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = Task(**json.loads(line))
                tasks[t.task_id] = t

    fx, ranker, cal, policy = load_variant(variant, out, E5Embedder(), tasks)
    shortlister = CatBoostShortlister(fx, ranker, cal, mode="topk", k=args.k, policy=policy)

    kinds = set(args.bilgiler) if args.bilgiler is not None else infer_kinds(args.onceki)
    decision = shortlister.decide(args.talimat, args.onceki, kinds)

    print(f"\nTalimat : {args.talimat}")
    print(f"Önceki  : {' -> '.join(args.onceki) or '(yok, ilk adım)'}")
    print(f"Bilgiler: {', '.join(sorted(kinds)) or '(yok)'}\n")
    print(f"LLM'e gidecek ilk {args.k} araç:")
    for i, (tool, p) in enumerate(zip(decision.ranked[: args.k], decision.probs[: args.k]), 1):
        print(f"  {i:>2}. {tool:<26} olasılık {p:.3f}")


if __name__ == "__main__":
    main()
