"""Order-effect checks that need no new model calls.

1. Generation: order of the two samples per context (D of sample 0 vs sample 1, per generator x variant).
2. Labeling: does an item's position in its 20-item batch change validity against AnnoMI expert labels,
   or agreement among the three labelers (AnnoMI, ESConv human turns)?
3. Judging: does position in the 8-item batch change coherence, given generator x variant x context?
4. Human vs vote state shares by variant in Set B, which annotators read in shuffled order.
Writes results/order_effects/summary.json.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from sklearn.metrics import cohen_kappa_score
from eval_stat import load_turns
from generate import select_contexts
from metrics import ci, cluster_bootstrap, conditional_divergence, eligible_cells
from statmodels import STATES, build_prefixes
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/order_effects"; OUT.mkdir(parents=True, exist_ok=True)
API = ["claude", "gemini", "gpt"]
res = {}
rng = np.random.default_rng(7)

def slope_ci(d, y, x, by, B=1000):
    """OLS slope of y on x after removing group means `by`; conversation-clustered bootstrap."""
    d = d.dropna(subset=[y]).copy()
    yy = d[y] - d.groupby(by)[y].transform("mean"); xx = d[x] - d.groupby(by)[x].transform("mean")
    g = pd.DataFrame(dict(c=d.conv_id, xy=xx * yy, xx=xx * xx)).groupby("c").sum()
    est = g.xy.sum() / g.xx.sum(); n = len(g); w = rng.multinomial(n, np.ones(n) / n, size=B)
    s = (w @ g.xy.to_numpy()) / (w @ g.xx.to_numpy())
    return [float(est)] + [float(v) for v in np.percentile(s, [2.5, 97.5])]

# 1 + 3
ONLY = os.environ.get("ORDER_DS")
for ds, n, fn, nmin in (("annomi", 100, "annomi_annotations_api", 5), ("esconv", 500, "esconv_annotations_api_n500", 10)):
    if ONLY and ds != ONLY: continue
    P = build_prefixes(load_turns(ds)); ctx = select_contexts(P, n).reset_index(drop=True); st = STATES[ds]
    cells = eligible_cells(ctx, nmin)
    a = pd.read_parquet(ROOT / f"data/generated/{fn}.parquet"); g = a[a.llm.isin(API)]
    ix = pd.MultiIndex.from_frame(ctx[["conv_id", "turn_idx"]])
    S = {}
    for (l, m, s), x in g.groupby(["llm", "model", "sample"]):
        S[(l, m, s)] = pd.crosstab([x.conv_id, x.turn_idx], x.realized).reindex(columns=st, fill_value=0).reindex(ix, fill_value=0).to_numpy(float) + 1e-9
    D = {k: conditional_divergence(ctx, v, st, cells)[0] for k, v in S.items()}
    def stat(i):
        Pi = ctx.iloc[i].reset_index(drop=True); d = {k: conditional_divergence(Pi, v[i], st, cells)[0] for k, v in S.items()}
        return {m: np.mean([d[(l, m, 1)] - d[(l, m, 0)] for l in API]) for m in ("M1", "M2", "M3", "M4", "M5")}
    pt = stat(np.arange(len(ctx))); bt = cluster_bootstrap(ctx, stat, B=int(os.environ.get("ORDER_B", 150)), seed=3)
    res[f"{ds}_sample2_minus_sample1_D"] = {m: [pt[m], *map(float, ci(bt[m], pt[m]))] for m in pt}
    res[f"{ds}_D_by_sample"] = {m: [float(np.mean([D[(l, m, s)] for l in API])) for s in (0, 1)] for m in pt}
    res[f"{ds}_M5_lowest_vs_M1M2_both_samples"] = bool(all(D[(l, "M5", s)] < min(D[(l, "M1", s)], D[(l, "M2", s)]) for l in API for s in (0, 1)))
np.random.seed(0)
# 2 labeling, human turns: batches run in file order
for ds in ("annomi", "esconv"):
    P = build_prefixes(pd.read_parquet(ROOT / f"data/processed/{ds}_turns.parquet")).reset_index(drop=True)
    L = pd.DataFrame({k: pd.read_parquet(ROOT / f"data/labels/{ds}_user_states_{k}.parquet").label.to_numpy() for k in ("claude", "gpt", "gemini")})
    L["conv_id"] = P.conv_id; L["pos"] = np.arange(len(P)) % 20 + 1; L["unan"] = (L[["claude", "gpt", "gemini"]].nunique(axis=1) == 1).astype(float)
    L["one"] = 1
    if ds == "annomi":
        L["vote"] = pd.read_parquet(ROOT / "data/labels/annomi_user_states_ensemble.parquet").label.to_numpy(); L["y"] = P.y
        L["ok"] = (L.vote == L.y).astype(float)
        res["annomi_vote_correct_slope_per_position"] = slope_ci(L, "ok", "pos", "y")
        L["q"] = pd.cut(L.pos, [0, 5, 10, 15, 20], labels=["1-5", "6-10", "11-15", "16-20"])
        res["annomi_vote_kappa_by_position"] = {q: float(cohen_kappa_score(x.y, x.vote)) for q, x in L.groupby("q", observed=True)}
        for s in STATES[ds]:
            L["is"] = (L.vote == s).astype(float); res[f"annomi_share_{s}_slope_per_position"] = slope_ci(L, "is", "pos", "y")
    res[f"{ds}_unanimous_slope_per_position"] = slope_ci(L, "unan", "pos", "one")
# 3 judging. AnnoMI: single run, sample 0 in file order, batches of 8
a = pd.read_parquet(ROOT / "data/generated/annomi_annotations_api.parquet"); j = a[a["sample"] == 0].reset_index(drop=True)
j["pos"] = np.arange(len(j)) % 8 + 1; j["cell"] = j.llm + j.model
res["annomi_coherence_slope_per_position"] = slope_ci(j[j.llm.isin(API)], "coherence", "pos", "cell")
res["annomi_judge_positions_per_variant"] = {m: sorted(map(int, x.pos.unique())) for m, x in j[j.llm.isin(API)].groupby("model")}
# 4 Set B
h = pd.read_csv(ROOT / "annotation/release/human_annotations_labels_only.csv"); b = h[(h.set == "B") & (h.item_id != "B169")]
tab = {}
for (c, v), x in b.groupby(["corpus", b.variant.fillna("human")]):
    tab[f"{c}|{v}"] = {w: x[col].value_counts(normalize=True).round(3).to_dict() for w, col in (("A", "annotator_A_state"), ("B", "annotator_B_state"), ("vote", "llm_vote"))} | {
        "n": len(x), "agree_vote_A": float((x.annotator_A_state == x.llm_vote).mean()), "agree_vote_B": float((x.annotator_B_state == x.llm_vote).mean())}
res["setB_state_shares"] = tab
json.dump(res, open(OUT / (f"summary_{ONLY}.json" if ONLY else "summary.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
