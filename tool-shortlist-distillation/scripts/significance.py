"""README'deki istatistiksel anlamlılık tablosunu hesaplar.

Benchmark'ı yeniden çalıştırmıyor, API çağrısı yapmıyor:

    uv run --extra export python scripts/significance.py

Girdiler:
- results/per_task_results.csv: görev bazında başarı ve süre (20 test görevi)
- dataset/tool_shortlist_dataset.xlsx: 100 karar noktasında araç sıraları

CSV'yi ham ölçümlerden yeniden üretmek için (results/small/ gerekir) --export ekleyin.

Yöntem:
- Evet/hayır sonuçlar: exact McNemar. Süre: Wilcoxon signed-rank. İkisi de eşleştirilmiş.
- %95 güven aralığı: bootstrap. Aynı ailenin görevleri birbirine benzediği için
  görevler değil, şablon aileleri örnekleniyor.
- p (Holm): aynı soruyu soran testler kendi grubunda düzeltiliyor.

Yazar: Umut Şahin
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "per_task_results.csv"
XLSX = ROOT / "dataset" / "tool_shortlist_dataset.xlsx"
SMALL = ROOT / "results" / "small"

FULL, FULL_NATIVE = "A_full", "A_native"
TOP9, ADAPTIVE, TOP9_NATIVE = "D_cb_top9[llm]", "E_cb_adaptive[llm]", "D_cb_top9_native[llm]"
HAIKU, QWEN_4B, QWEN_1_7B = "claude-haiku-5-5", "qwen3:4b-instruct", "qwen3:1.7b"
LOCAL_PAIRS = [(FULL, TOP9), (FULL, ADAPTIVE), (FULL_NATIVE, TOP9_NATIVE)]
HAIKU_PAIRS = [(FULL, TOP9), (FULL, ADAPTIVE), (FULL, "B_bm25_top9"), (FULL, "C_e5_top9")]


def export_csv() -> None:
    sources = {
        HAIKU: [SMALL / "raw_benchmark.jsonl"],
        QWEN_4B: sorted((SMALL / "local_qwen3_4b-instruct").glob("raw_*.jsonl")),
        QWEN_1_7B: sorted((SMALL / "local_qwen3_1.7b").glob("raw_*.jsonl")),
    }
    rows = []
    for model, files in sources.items():
        for file in files:
            for line in file.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                rows.append({"model": model, "arm": r["arm"], "task_id": r["task_id"], "family": r["family"],
                             "success": int(r["success"]), "total_s": round(r["total_ms"] / 1000, 3)})
    pd.DataFrame(rows).to_csv(CSV, index=False, lineterminator="\n")


def mcnemar(old: np.ndarray, new: np.ndarray) -> tuple[int, int, float]:
    """Yalnız yeninin ve yalnız eskinin başardığı sayılar ile exact p değeri."""
    wins, losses = int((new > old).sum()), int((old > new).sum())
    p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return wins, losses, p


def family_ci(diff: np.ndarray, family: np.ndarray, n: int = 10_000) -> np.ndarray:
    rng = np.random.default_rng(0)
    groups = [diff[family == f] for f in np.unique(family)]
    means = [np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
             for _ in range(n)]
    return np.percentile(means, [2.5, 97.5])


def holm(pvalues: list[float]) -> list[float]:
    out, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(np.argsort(pvalues)):
        running = max(running, min(1.0, pvalues[i] * (len(pvalues) - rank)))
        out[i] = running
    return out


def show(title: str, rows: list[dict]) -> None:
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p (Holm)"] = p
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6f}" if abs(v) < 0.01 else f"{v:.3f}"))


def main() -> None:
    if "--export" in sys.argv[1:]:
        export_csv()
    data = pd.read_csv(CSV)

    ranks = pd.read_excel(XLSX, sheet_name="Test_Karsilastirma")
    bm25 = (ranks["bm25_sirasi"] <= 9).to_numpy(int)
    catboost = (ranks["catboost_oracle_sirasi"] <= 9).to_numpy(int)
    family = ranks["task_id"].str.rsplit("-", n=1).str[0].to_numpy()
    wins, losses, p = mcnemar(bm25, catboost)
    lo, hi = family_ci(catboost - bm25, family) * 100
    show("Recall@9, CatBoost (oracle) - BM25, 100 karar noktası",
         [{"BM25 %": bm25.mean() * 100, "CatBoost %": catboost.mean() * 100, "kazanan-kaybeden": f"{wins}-{losses}",
           "fark alt": lo, "fark üst": hi, "p": p}])

    def pair(model: str, old: str, new: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        sub = data[data["model"] == model].set_index("task_id")
        a = sub[sub["arm"] == old].sort_index()
        b = sub[sub["arm"] == new].sort_index()
        if len(a) == 0 or not a.index.equals(b.index):
            raise ValueError(f"görevler eşleşmiyor: {model} {old} {new}")
        return a, b

    local = [(m, old, new) for m in (QWEN_4B, QWEN_1_7B) for old, new in LOCAL_PAIRS]
    for title, comparisons in (("Başarı, Haiku (puan)", [(HAIKU, *c) for c in HAIKU_PAIRS]),
                               ("Başarı, lokal Qwen3 (puan)", local)):
        rows = []
        for model, old, new in comparisons:
            a, b = pair(model, old, new)
            x, y = a["success"].to_numpy(), b["success"].to_numpy()
            wins, losses, p = mcnemar(x, y)
            lo, hi = family_ci(y - x, a["family"].to_numpy()) * 100
            rows.append({"model": model, "kol": new, "referans": old, "eski %": x.mean() * 100, "yeni %": y.mean() * 100,
                         "kazanan-kaybeden": f"{wins}-{losses}", "fark alt": lo, "fark üst": hi, "p": p})
        show(title, rows)

    rows = []
    for model, old, new in local:
        a, b = pair(model, old, new)
        x, y = a["total_s"].to_numpy(), b["total_s"].to_numpy()
        lo, hi = family_ci(x - y, a["family"].to_numpy())
        rows.append({"model": model, "kol": new, "referans": old, "eski sn": x.mean(), "yeni sn": y.mean(),
                     "kazanç sn": (x - y).mean(), "alt": lo, "üst": hi, "p": wilcoxon(x, y).pvalue})
    show("Görev süresi, lokal Qwen3 (pozitif = kısa liste daha hızlı)", rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
