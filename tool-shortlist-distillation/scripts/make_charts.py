"""Makale ve README için grafikleri results/ altındaki mevcut ölçümlerden çizer.

Benchmark'ı yeniden çalıştırmıyor, API çağrısı yapmıyor. Sayıların hepsi
summary.json dosyalarından okunuyor, yani makaledeki tablolarla birebir aynı.
Sonuçlar değişirse bu script'i tekrar çalıştırmak yeterli:

    uv run python scripts/make_charts.py

Çıktı: docs/images/chart_*.png (Medium SVG desteklemediği için PNG)

Yazar: Umut Şahin
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "docs" / "images"
RES = ROOT / "results"

# Renk mantığı: gri tonları referans yöntemler, mavi CatBoost. Okuyan "mavi olan benim
# yöntemim" diye hemen anlasın. Kırmızı/yeşil karışıklığı olmasın diye o çifti kullanmıyorum.
GRAY_DARK, GRAY_LIGHT, TAN, BLUE, BLUE_LIGHT = "#555b66", "#aab0ba", "#c9a66b", "#1f6fb2", "#7fb2dd"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(v: float) -> str:
    return f"%{v * 100:.0f}".replace(".", ",")


def bar_labels(ax, bars, fmt, pad=0.01):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad * ax.get_ylim()[1], fmt(b.get_height()),
                ha="center", va="bottom", fontsize=10)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("yazıldı:", (OUT / name).relative_to(ROOT.parent).as_posix())


# ---------------------------------------------------------------------------
def chart_retrieval() -> None:
    """Doğru araç ilk 9'da mı, 1. sırada mı? (büyük offline koşu, 100 karar noktası)"""
    off = load(RES / "full" / "summary.json")["offline"]
    names = [("BM25", "bm25", TAN), ("e5", "e5", GRAY_LIGHT), ("CatBoost", "catboost[oracle]", BLUE)]
    metrics = [("recall@9", "Doğru araç ilk 9'da"), ("top1", "Doğru araç 1. sırada")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (key, title) in zip(axes, metrics):
        vals = [off[k][key] for _, k, _ in names]
        bars = ax.bar([n for n, _, _ in names], vals, color=[c for _, _, c in names], width=0.62)
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
        ax.set_yticks([0, .25, .5, .75, 1], ["%0", "%25", "%50", "%75", "%100"])
        bar_labels(ax, bars, pct, pad=0.012)
    axes[0].axhline(0.95, color="#999", ls="--", lw=1)
    # Yazıyı e5 çubuğunun üstündeki boşluğa koyuyorum, diğer çubuk etiketlerine binmesin.
    axes[0].text(1, 0.955, "hedef %95", ha="center", va="bottom", fontsize=9, color="#777")
    fig.suptitle("Kısa liste doğru aracı tutuyor mu? (50 test görevi, 100 karar noktası)",
                 x=0.01, ha="left", fontsize=12, y=1.02)
    save(fig, "chart_retrieval.png")


def chart_success_cost() -> None:
    """Haiku uçtan uca: başarı ve başarı başına maliyet. 20 görev."""
    e2e = {e["arm"]: e for e in load(RES / "small" / "summary.json")["e2e"]}
    arms = [("Tam\nkatalog", "A_full", GRAY_DARK), ("Katalog\n+ caching", "A_full_cached", GRAY_LIGHT),
            ("BM25\ntop-9", "B_bm25_top9", TAN), ("e5\ntop-9", "C_e5_top9", TAN),
            ("CatBoost\ntop-9", "D_cb_top9[llm]", BLUE), ("CatBoost\nadaptif", "E_cb_adaptive[llm]", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    x = range(len(arms))
    ax = axes[0]
    vals = [e2e[k]["success_rate"] for _, k, _ in arms]
    bars = ax.bar(x, vals, color=[c for _, _, c in arms], width=0.65)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, .25, .5, .75, 1], ["%0", "%25", "%50", "%75", "%100"])
    ax.set_xticks(list(x), [n for n, _, _ in arms], fontsize=9)
    ax.set_title("Görev başarısı")
    bar_labels(ax, bars, pct, pad=0.012)
    ax = axes[1]
    vals = [e2e[k]["cost_per_success_usd"] * 1000 for _, k, _ in arms]
    bars = ax.bar(x, vals, color=[c for _, _, c in arms], width=0.65)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_xticks(list(x), [n for n, _, _ in arms], fontsize=9)
    ax.set_title("1.000 başarılı görevin maliyeti ($)")
    bar_labels(ax, bars, lambda v: f"${v:.2f}".replace(".", ","), pad=0.012)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    fig.suptitle("Claude Haiku 5.5 ile uçtan uca agent (20 test görevi; 1 görev = 5 puan)",
                 x=0.01, ha="left", fontsize=12, y=1.03)
    save(fig, "chart_success_cost.png")


def chart_tokens() -> None:
    """LLM'e her çağrıda giden araç tanımı tokenı."""
    e2e = {e["arm"]: e for e in load(RES / "small" / "summary.json")["e2e"]}
    arms = [("Tam katalog", "A_full", GRAY_DARK), ("CatBoost\ntop-9", "D_cb_top9[llm]", BLUE),
            ("CatBoost\nadaptif", "E_cb_adaptive[llm]", BLUE_LIGHT),
            ("CatBoost top-1\n+ fallback", "F_cb_top1_fallback[llm]", BLUE_LIGHT)]
    vals = [e2e[k]["mean_schema_tokens"] for _, k, _ in arms]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar([n for n, _, _ in arms], vals, color=[c for _, _, c in arms], width=0.6)
    ax.set_ylim(0, max(vals) * 1.15)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    bar_labels(ax, bars, lambda v: f"{v:,.0f}".replace(",", "."), pad=0.01)
    cut = 1 - vals[1] / vals[0]
    # Ok ucu "887" yazısının üstünde bitsin, yazıya binmesin.
    ax.annotate(f"%{cut * 100:.1f} azalma".replace(".", ","), xy=(1, vals[1] + 520), xytext=(1, vals[0] * 0.55),
                ha="center", fontsize=11, color=BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.5))
    ax.set_title("LLM'e her çağrıda giden araç tanımı tokenı", pad=12)
    save(fig, "chart_tokens.png")


def chart_local() -> None:
    """Lokal Qwen3 4B: görev süresi ve GPU enerjisi, aynı çağırma biçimi içinde karşılaştırma."""
    rows = {e["arm"]: e for e in load(RES / "small" / "local_qwen3_4b-instruct" / "summary.json")["e2e"]}
    groups = [("JSON modu", [("Tam katalog", "A_full", GRAY_DARK), ("CatBoost top-9", "D_cb_top9[llm]", BLUE)]),
              ("Native tool calling", [("Tam katalog", "A_native", GRAY_DARK),
                                       ("CatBoost top-9", "D_cb_top9_native[llm]", BLUE)])]
    metrics = [("task_time_mean_s", "Görev süresi (sn)", lambda v: f"{v:.1f}".replace(".", ",")),
               ("energy_wh_per_task", "GPU enerjisi (Wh / görev)", lambda v: f"{v:.2f}".replace(".", ","))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    w = 0.36
    for ax, (key, title, fmt) in zip(axes, metrics):
        top = max(rows[k][key] for _, arms in groups for _, k, _ in arms)
        for gi, (_, arms) in enumerate(groups):
            for ai, (label, k, color) in enumerate(arms):
                b = ax.bar(gi + (ai - 0.5) * w, rows[k][key], w * 0.95, color=color, label=label if gi == 0 else None)
                ax.text(gi + (ai - 0.5) * w, rows[k][key] + top * 0.015, fmt(rows[k][key]), ha="center",
                        va="bottom", fontsize=10)
            full, cb = rows[arms[0][1]][key], rows[arms[1][1]][key]
            ax.text(gi, -top * 0.17, f"{full / cb:.1f}x".replace(".", ",") + " daha az", ha="center",
                    fontsize=10, color=BLUE, fontweight="bold")
        ax.set_xticks([0, 1], [g for g, _ in groups])
        ax.tick_params(axis="x", pad=2)
        ax.set_ylim(0, top * 1.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_title(title)
    axes[0].legend(frameon=False, loc="upper right", fontsize=10)
    fig.suptitle("Lokal Qwen3 4B Instruct, RTX 5070 Ti Laptop (20 test görevi, önbelleksiz tam katalogla karşılaştırma)",
                 x=0.01, ha="left", fontsize=12, y=1.03)
    fig.subplots_adjust(bottom=0.2)
    save(fig, "chart_local_qwen.png")


def chart_success_local() -> None:
    """Lokal 4B başarı oranı. Küçük örneklem uyarısı grafiğin içinde."""
    rows = {e["arm"]: e for e in load(RES / "small" / "local_qwen3_4b-instruct" / "summary.json")["e2e"]}
    pairs = [("JSON", "A_full", "D_cb_top9[llm]"), ("Native", "A_native", "D_cb_top9_native[llm]")]
    fig, ax = plt.subplots(figsize=(6, 4))
    w = 0.36
    for gi, (g, full, cb) in enumerate(pairs):
        for ai, (k, c, lab) in enumerate([(full, GRAY_DARK, "Tam katalog"), (cb, BLUE, "CatBoost top-9")]):
            v = rows[k]["success_rate"]
            ax.bar(gi + (ai - 0.5) * w, v, w * 0.95, color=c, label=lab if gi == 0 else None)
            ax.text(gi + (ai - 0.5) * w, v + 0.015, pct(v), ha="center", va="bottom", fontsize=10)
    ax.set_xticks([0, 1], [p[0] for p in pairs])
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, .25, .5, .75, 1], ["%0", "%25", "%50", "%75", "%100"])
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("Qwen3 4B görev başarısı")
    ax.text(0, -0.17, "20 görev; fark istatistiksel olarak anlamlı değil (McNemar p = 0,06 ve 0,50)",
            transform=ax.transAxes, fontsize=8.5, color="#666")
    save(fig, "chart_local_success.png")


if __name__ == "__main__":
    chart_retrieval()
    chart_success_cost()
    chart_tokens()
    chart_local()
    chart_success_local()
