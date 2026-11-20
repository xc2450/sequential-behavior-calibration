"""Submission figures (300-dpi TIFF + PNG) and tables, built only from results/*.csv.

Usage: .venv/bin/python paper/make_figures.py
Writes paper/figures/fig{2,3,4}.{tif,png} and paper/tables/*.csv.
Figure 1 (design diagram) lives in the manuscript document.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG, TAB = ROOT / "results", ROOT / "paper/figures", ROOT / "paper/tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ACCENT, GREY, INK, QUIET, GRID = "#2a78d6", "#9a9893", "#0b0b0b", "#52514e", "#e4e3df"
# one colour per kind of state, the same in both corpora: uptake blue, pushback orange, disclosure aqua, neutral grey
STATE_COLOR = {"change": "#2a78d6", "accept": "#2a78d6", "sustain": "#eb6834", "resist": "#eb6834",
               "disclose": "#1baf7a", "neutral": "#8a8883"}
API = ["claude", "gpt", "gemini"]
GEN_NAMES = {"claude": "Claude Opus 5.5", "gpt": "GPT-6 Astra", "gemini": "Gemini 4 Argon",
             "qwen3b": "Qwen2.5 3B", "llama3b": "Llama-3.2 3B"}
VARIANTS = ["M1", "M2", "M3", "M4", "M5"]
VAR_NAMES = {"M1": "M1 generic", "M2": "M2 persona", "M3": "M3 global", "M4": "M4 Markov", "M5": "M5 conditional"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": QUIET,
                     "axes.labelcolor": INK, "xtick.color": QUIET, "ytick.color": QUIET,
                     "axes.spines.top": False, "axes.spines.right": False,
                     # Frontiers: solid lines at least 2 pt wide
                     "axes.linewidth": 2, "xtick.major.width": 2, "ytick.major.width": 2})


def save(fig, name):
    """Write PNG + RGB TIFF at 300 dpi, no wider than 180 mm (Frontiers two-column width)."""
    from PIL import Image
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    im = Image.open(FIG / f"{name}.png").convert("RGB")
    max_px = round(180 / 25.4 * 300)
    assert im.width <= max_px, f"{name} is {im.width}px wide, over 180 mm; shrink figsize"
    im.save(FIG / f"{name}.png", dpi=(300, 300))
    im.save(FIG / f"{name}.tif", dpi=(300, 300), compression="tiff_lzw")


def fig2_state_models():
    """D for M3/M4/M5 on the full test sets, with the noise floor."""
    panels = [("AnnoMI, test split (26 conv.)", "annomi"), ("AnnoMI, 5-fold CV (133 conv.)", "annomi_cv"),
              ("ESConv, test split (260 conv.)", "esconv_rich_primary")]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.6))
    rows = []
    for ax, (title, ds) in zip(axes, panels):
        if ds == "annomi_cv":
            s = pd.read_csv(RES / ds / "cv_summary.csv").set_index("model")
            prim = json.load(open(RES / ds / "cv_meta.json"))["m5_primary"]
            s["test_logloss"], s["test_brier"] = s.oof_logloss, s.oof_brier
        else:
            s = pd.read_csv(RES / ds / "stat_summary.csv").set_index("model")
            prim = json.load(open(RES / ds / "stat_meta.json"))["m5_primary"]
        order = ["M3_global", "M4_markov", prim]
        labels = ["M3 global", "M4 Markov", "M5 conditional"]
        for i, m in enumerate(order):
            r = s.loc[m]
            c = ACCENT if i == 2 else GREY
            ax.errorbar(r.D_cond, i, xerr=[[r.D_cond - r.D_lo], [r.D_hi - r.D_cond]], fmt="o", color=c,
                        ms=5, capsize=0, elinewidth=2)
            ax.text(r.D_hi + 0.002, i, f"{r.D_cond:.3f}", va="center", color=INK, fontsize=8)
            rows.append(dict(analysis=ds, model=labels[i], D=r.D_cond, lo=r.D_lo, hi=r.D_hi, noise_floor=r.D_floor,
                             test_logloss=r.test_logloss, test_brier=r.test_brier))
        floor = s.loc[prim].D_floor
        ax.axvline(floor, color=QUIET, ls="--", lw=2)
        ax.text(floor, 2.55, " noise floor", color=QUIET, fontsize=8, va="bottom")
        ax.set_yticks(range(3), labels if ax is axes[0] else [""] * 3)
        ax.set_ylim(-0.6, 2.9)
        ax.set_xlim(0, max(s.loc[order].D_hi) * 1.3)
        ax.set_xlabel("D (lower is better)")
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    fig.suptitle("Conditional calibration (M5) matches human next-state behavior most closely", x=0.01, ha="left",
                 fontsize=9.5, color=INK, y=1.04)
    fig.tight_layout()
    save(fig, "fig2_state_models")
    pd.DataFrame(rows).to_csv(TAB / "table_state_models.csv", index=False)


def llm_panel(ds, tag, gens):
    f = pd.read_csv(RES / tag / "llm_fidelity.csv")
    f = f[f.reference == "gold"]
    m6 = f[f.sim == "sampler|M6"].iloc[0]
    out = []
    for g in gens:
        for v in VARIANTS:
            r = f[f.sim == f"{g}|{v}"]
            if len(r):
                r = r.iloc[0]
                out.append(dict(corpus=ds, generator=g, variant=v, D=r.D_cond, lo=r.D_lo, hi=r.D_hi))
    return pd.DataFrame(out), m6


def fig3_generated():
    """D of generated text by generator and variant; M6 sampler as reference."""
    specs = [("AnnoMI, 100 contexts", "annomi", "annomi", API + ["qwen3b", "llama3b"]),
             ("ESConv, 500 contexts", "esconv", "esconv_n500", API)]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.8), gridspec_kw={"width_ratios": [5, 3]}, sharey=False)
    allrows = []
    for ax, (title, ds, tag, gens) in zip(axes, specs):
        d, m6 = llm_panel(ds, tag, gens)
        allrows.append(d)
        for gi, g in enumerate(gens):
            for vi, v in enumerate(VARIANTS):
                r = d[(d.generator == g) & (d.variant == v)]
                if not len(r):
                    continue
                r = r.iloc[0]
                x = gi + (vi - 2) * 0.15
                c = ACCENT if v == "M5" else GREY
                alpha = 1 if v in ("M5", "M1", "M2") else 0.6
                ax.errorbar(x, r.D, yerr=[[r.D - r.lo], [r.hi - r.D]], fmt="o" if v != "M2" else "s", color=c,
                            alpha=alpha, ms=3.5, elinewidth=2, capsize=0)
        ax.axhline(m6.D_cond, color=QUIET, ls="--", lw=2)
        ax.set_xticks(range(len(gens)), [GEN_NAMES[g].replace(" ", "\n", 1) for g in gens], fontsize=8)
        ax.set_ylabel("Conditional divergence D")
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
    fig.text(0.01, -0.06, "Within each generator, left to right: M1 generic, M2 persona (square), M3 global, M4 Markov, M5 conditional (blue).\n"
             "Bars: 95% conversation-clustered bootstrap intervals. Dashed line: M5 sampler without text (M6).", fontsize=8, color=QUIET)
    fig.suptitle("Calibrated generation (M5) is closest to human behavior for every capable generator", x=0.01,
                 ha="left", fontsize=9.5, color=INK, y=1.02)
    fig.tight_layout()
    save(fig, "fig3_generated_fidelity")
    pd.concat(allrows).to_csv(TAB / "table_generated_fidelity.csv", index=False)


def fig4_state_mix():
    """Share of each state: human vs uncalibrated (M1, M2) vs M5, averaged over the API generators."""
    specs = [("AnnoMI", "annomi", ["change", "neutral", "sustain"]),
             ("ESConv", "esconv_n500", ["accept", "disclose", "neutral", "resist"])]
    # AnnoMI order puts neutral in the middle; ESConv likewise keeps uptake first and pushback last
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 3.6))
    rows = []
    for ax, (title, tag, states) in zip(axes, specs):
        f = pd.read_csv(RES / tag / "llm_fidelity.csv")
        f = f[f.reference == "gold"]
        hd = json.load(open(RES / tag / "llm_meta.json"))["human_dist"]
        bars = [("Human", [hd.get(s, 0) for s in states])]
        for v in ("M1", "M2", "M5"):
            sub = f[f.sim.isin([f"{g}|{v}" for g in API])]
            bars.append((VAR_NAMES[v], [sub[f"share_{s}"].mean() for s in states]))
        for bi, (name, vals) in enumerate(bars):
            left = 0
            for si, (s, val) in enumerate(zip(states, vals)):
                ax.barh(bi, val, left=left, color=STATE_COLOR[s], edgecolor="white", linewidth=2, height=0.7)
                if val >= 0.07:
                    ax.text(left + val / 2, bi, f"{val:.0%}", ha="center", va="center", fontsize=8, color="white")
                left += val
                rows.append(dict(corpus=title, source=name, state=s, share=val))
        ax.set_yticks(range(len(bars)), [b[0] for b in bars])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK)
        ax.legend([plt.Rectangle((0, 0), 1, 1, color=STATE_COLOR[st]) for st in states], states,
                  ncol=len(states), frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0))
    fig.suptitle("Uncalibrated simulators distort the state mix; M5 restores it (API generators averaged)", x=0.01,
                 ha="left", fontsize=9.5, color=INK, y=1.02)
    fig.tight_layout()
    save(fig, "fig4_state_mix")
    pd.DataFrame(rows).to_csv(TAB / "table_state_mix.csv", index=False)


if __name__ == "__main__":
    fig2_state_models()
    fig3_generated()
    fig4_state_mix()
    print("figures:", sorted(p.name for p in FIG.iterdir()))
