"""Additional analyses requested in peer review (second reviewer).

Usage: python src/revision_checks.py ablation | cv | labeler | setb | generated <annomi|esconv>

ablation   Which predictors of the conditional state model matter? Fits, with the main protocol
           (settings chosen by validation log loss, refit on train+val, one test evaluation):
             M4            first-order Markov
             no_strategy   previous two states, position, topic      (M5 without the counselor's move)
             strategy_only previous state x counselor strategy       (M4 plus the counselor's move)
             M5            all of the above (primary, "rich")
cv         The same ladder in the AnnoMI 5-fold cross-validation, plus base-vs-rich M5.
labeler    Agreement of the three-model vote with each human annotator on Set B, by corpus,
           variant, generator and state, and the direction of the disagreements.
generated  For generated text: paired coherence differences, persona (M2 - M1) differences in D,
           D when the labeler from the generator's own family is left out, and (ESConv) D without
           the 100 pilot contexts. Conversation-clustered bootstrap throughout.
Output: results/revision_checks/*.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_stat import load_turns
from metrics import ci, cluster_bootstrap, conditional_divergence, eligible_cells, log_loss_brier, noise_floor
from statmodels import STATES, Conditional, Markov, build_prefixes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/revision_checks"
OUT.mkdir(parents=True, exist_ok=True)
CS = (0.03, 0.1, 0.3, 1.0, 3.0)
B = int(os.environ.get("REV_B", 1000))


def ladder(states):
    return {
        "M4": [Markov(states, a) for a in (0.1, 0.5, 1.0, 2.0)],
        "no_strategy": [Conditional(states, feats=("b_prev", "b_prev2", "pos", "topic"), interactions=(), C=C) for C in CS],
        "strategy_only": [Conditional(states, feats=("b_prev", "s"), interactions=(("b_prev", "s"),), C=C) for C in CS],
        "M5": [Conditional(states, feats=("b_prev", "b_prev2", "s", "pos", "topic"), C=C) for C in CS],
        "M5_base": [Conditional(states, C=C) for C in CS],
        "base_no_strategy": [Conditional(states, feats=("b_prev", "pos"), interactions=(), C=C) for C in CS],
    }


PAIRS = [("M5", "no_strategy"), ("M5", "M4"), ("no_strategy", "M4"), ("strategy_only", "M4"),
         ("M5", "strategy_only"), ("M5_base", "base_no_strategy"), ("M5_base", "M5")]


def summarize(P, proba, states, cells, seed):
    def stats(idx):
        Pi = P.iloc[idx].reset_index(drop=True)
        o = {}
        for k, pr in proba.items():
            o[f"D|{k}"] = conditional_divergence(Pi, pr[idx], states, cells)[0]
            o[f"LL|{k}"] = log_loss_brier(Pi, pr[idx], states)[0]
        return o
    point = stats(np.arange(len(P)))
    boot = cluster_bootstrap(P, stats, B=B, seed=seed)
    res = {"models": {}, "differences": {}}
    for k, pr in proba.items():
        lo, hi = ci(boot[f"D|{k}"], point[f"D|{k}"])
        res["models"][k] = dict(D=point[f"D|{k}"], D_ci=[max(lo, 0), hi], logloss=point[f"LL|{k}"],
                                noise_floor=noise_floor(P, pr, states, cells))
    for a, b in PAIRS:
        o = {}
        for m in ("D", "LL"):
            d = boot[f"{m}|{a}"] - boot[f"{m}|{b}"]
            dp = point[f"{m}|{a}"] - point[f"{m}|{b}"]
            lo, hi = ci(d, dp)
            o[m] = [dp, lo, hi]
        res["differences"][f"{a} - {b}"] = o
    return res


def ablation():
    out = {}
    for ds in ("annomi", "esconv"):
        states = STATES[ds]
        P = build_prefixes(load_turns(ds))
        tr, va, te = (P[P.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
        dev = pd.concat([tr, va], ignore_index=True)
        proba, hp = {}, {}
        for name, cands in ladder(states).items():
            sc = [log_loss_brier(va, m.fit(tr).predict_proba(va), states)[0] for m in cands]
            best = cands[int(np.argmin(sc))]
            hp[name] = getattr(best, "C", getattr(best, "alpha", None))
            proba[name] = best.fit(dev).predict_proba(te)
        res = summarize(te, proba, states, eligible_cells(te, 10), seed=1)
        res["chosen_setting"] = hp
        res["n_test_turns"], res["n_test_conversations"] = len(te), int(te.conv_id.nunique())
        out[ds] = res
        print(ds, json.dumps(res, indent=1))
    json.dump(out, open(OUT / "ablation_test.json", "w"), indent=1)


def cv():
    from cv_annomi import K, SEED, folds
    states = STATES["annomi"]
    P = build_prefixes(load_turns("annomi")).reset_index(drop=True)
    fold = folds(P)
    oof = {n: np.zeros((len(P), len(states))) for n in ladder(states)}
    rng = np.random.default_rng(SEED + 1)
    for k in range(K):
        tr, te = P[fold != k], P[fold == k]
        convs = tr.conv_id.unique().copy()
        rng.shuffle(convs)
        inner = set(convs[: len(convs) // 4])
        itr, iva = tr[~tr.conv_id.isin(inner)], tr[tr.conv_id.isin(inner)]
        for name, cands in ladder(states).items():
            sc = [log_loss_brier(iva, m.fit(itr).predict_proba(iva), states)[0] for m in cands]
            oof[name][te.index] = cands[int(np.argmin(sc))].fit(tr).predict_proba(te)
    res = summarize(P, oof, states, eligible_cells(P, 10), seed=5)
    res["n_turns"], res["n_conversations"] = len(P), int(P.conv_id.nunique())
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUT / "ablation_annomi_cv.json", "w"), indent=1)


def kappa(a, b):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(a, b))


def labeler():
    h = pd.read_csv(ROOT / "annotation/release/human_annotations_labels_only.csv")
    b = h[(h.set == "B") & h.annotator_A_state.notna() & h.annotator_B_state.notna()].copy()
    b["variant"] = b.variant.fillna("human")
    b["generator"] = b.generator.fillna("human")
    out = {"by_variant": {}, "by_generator": {}, "by_state": {}, "direction": {}}

    def agree(g):
        o = dict(n=int(len(g)))
        for a in "AB":
            o[f"agree_{a}"] = float((g.llm_vote == g[f"annotator_{a}_state"]).mean())
            o[f"kappa_{a}"] = kappa(g.llm_vote, g[f"annotator_{a}_state"]) if g.llm_vote.nunique() > 1 else None
        o["agree_A_B"] = float((g.annotator_A_state == g.annotator_B_state).mean())
        return o
    for (c, v), g in b.groupby(["corpus", "variant"]):
        out["by_variant"][f"{c}|{v}"] = agree(g)
    for (c, gen), g in b[b.variant != "human"].groupby(["corpus", "generator"]):
        out["by_generator"][f"{c}|{gen}"] = agree(g)
    for c, g in b[b.variant != "human"].groupby("corpus"):
        for s in STATES[c]:
            o = {}
            for a in "AB":
                ha, v = g[f"annotator_{a}_state"], g.llm_vote
                o[f"recall_{a}"] = float((v[ha == s] == s).mean()) if (ha == s).any() else None
                o[f"precision_{a}"] = float((ha[v == s] == s).mean()) if (v == s).any() else None
                o[f"n_human_{a}"] = int((ha == s).sum())
            out["by_state"][f"{c}|{s}"] = o
        # direction of disagreement, uncalibrated (M1, M2) vs calibrated (M5)
        for grp, vs in (("M1_M2", ["M1", "M2"]), ("M5", ["M5"])):
            gg = g[g.variant.isin(vs)]
            for a in "AB":
                d = gg[gg.llm_vote != gg[f"annotator_{a}_state"]]
                tab = d.groupby([f"annotator_{a}_state", "llm_vote"]).size()
                out["direction"][f"{c}|{grp}|{a}"] = dict(n=int(len(gg)), n_disagree=int(len(d)),
                                                         annotator_to_vote={f"{i}->{j}": int(n) for (i, j), n in tab.items()})
    # expert-labelled AnnoMI client turns: direction of the vote's errors on real turns
    t = load_turns("annomi")
    e = pd.read_parquet(ROOT / "data/labels/annomi_user_states_ensemble.parquet")
    lab = [c for c in e.columns if c not in ("conv_id", "turn_idx")]
    col = "label" if "label" in e else lab[-1]
    m = t[t.role == "user"].merge(e[["conv_id", "turn_idx", col]], on=["conv_id", "turn_idx"])
    tab = pd.crosstab(m.state, m[col])
    out["annomi_expert_vs_vote_all_turns"] = {i: {j: int(tab.loc[i, j]) for j in tab.columns} for i in tab.index}
    out["annomi_vote_shares_vs_expert"] = dict(expert=m.state.value_counts(normalize=True).round(4).to_dict(),
                                               vote=m[col].value_counts(normalize=True).round(4).to_dict())
    print(json.dumps(out, indent=1))
    json.dump(out, open(OUT / "labeler_by_condition.json", "w"), indent=1)


def setb():
    """Set B scored with human labels only: divergence between the state mix of real turns and of
    generated turns (pooled over the three frontier generators), using each annotator's labels and,
    for comparison, the vote. Contexts are resampled for the intervals."""
    from metrics import jsd
    h = pd.read_csv(ROOT / "annotation/release/human_annotations_labels_only.csv")
    b = h[(h.set == "B") & h.annotator_A_state.notna() & h.annotator_B_state.notna()].copy()
    b["variant"] = b.variant.fillna("human")
    b["ctx"] = b.conv_id.astype(str) + "|" + b.turn_idx.astype(str)
    out = {}
    for c, g in b.groupby("corpus"):
        states, ids = STATES[c], sorted(g.ctx.unique())
        rng = np.random.default_rng(17)
        for col, name in (("annotator_A_state", "annotator_A"), ("annotator_B_state", "annotator_B"), ("llm_vote", "vote")):
            tab = {v: pd.crosstab(gg.ctx, gg[col]).reindex(index=ids, columns=states, fill_value=0).to_numpy(float)
                   for v, gg in g.groupby("variant")}
            def div(idx):
                H = tab["human"][idx].sum(0) + 0.5
                return {v: jsd(H, tab[v][idx].sum(0) + 0.5) for v in ("M1", "M2", "M5")}
            pt = div(np.arange(len(ids)))
            bt = pd.DataFrame([div(rng.integers(0, len(ids), len(ids))) for _ in range(2000)])
            o = {"divergence": pt, "n_contexts": len(ids)}
            for v in ("M1", "M2"):
                d = bt["M5"] - bt[v]
                lo, hi = ci(d, pt["M5"] - pt[v])
                o[f"M5 - {v}"] = [pt["M5"] - pt[v], lo, hi]
            d = bt["M2"] - bt["M1"]
            lo, hi = ci(d, pt["M2"] - pt["M1"])
            o["M2 - M1"] = [pt["M2"] - pt["M1"], lo, hi]
            out[f"{c}|{name}"] = o
    print(json.dumps(out, indent=1))
    json.dump(out, open(OUT / "setB_human_label_divergence.json", "w"), indent=1)


FAMILY = {"claude": "claude", "gpt": "gpt", "gemini": "gemini"}
MODELS = ["M1", "M2", "M3", "M4", "M5"]


def generated(ds):
    from eval_llm import annotate, prepare
    from generate import select_contexts
    n = 100 if ds == "annomi" else 500
    states = STATES[ds]
    turns, P, ctx, gen = prepare(ds, n, None if ds == "annomi" else list(FAMILY))  # ESConv main analysis: frontier generators only
    ann = annotate(ds, n, ctx, gen)
    ctx = ctx.reset_index(drop=True)
    ix = pd.MultiIndex.from_frame(ctx[["conv_id", "turn_idx"]])
    llms = sorted(set(ann.llm) - {"human"})
    frontier = [l for l in llms if l in FAMILY]
    res = {"n_contexts": len(ctx), "n_conversations": int(ctx.conv_id.nunique())}

    # ---- D from the full vote and with the generator's own family left out ----
    def counts(a, col=None, labelers=None):
        if labelers is None:
            c = pd.crosstab([a.conv_id, a.turn_idx], a[col])
        else:  # each remaining labeler contributes half a count; agreement gives one full count
            c = sum(pd.crosstab([a.conv_id, a.turn_idx], a[l]).reindex(columns=states, fill_value=0) * 0.5 for l in labelers)
        return c.reindex(columns=states, fill_value=0).reindex(ix, fill_value=0).to_numpy(float) + 1e-9

    sims, loo = {}, {}
    for l in llms:
        for m in MODELS:
            a = ann[(ann.llm == l) & (ann.model == m)]
            sims[f"{l}|{m}"] = counts(a, "realized")
            if l in FAMILY:
                loo[f"{l}|{m}"] = counts(a, labelers=[x for x in ("claude", "gpt", "gemini") if x != FAMILY[l]])
    cells = eligible_cells(ctx, 5 if n <= 100 else 10)

    def dstats(S, cells_, sub=None):
        def f(idx):
            Pi = (ctx if sub is None else sub).iloc[idx].reset_index(drop=True)
            return {k: conditional_divergence(Pi, v[idx], states, cells_)[0] for k, v in S.items()}
        return f

    def table(S, pairs, gens, cells_, sub=None, seed=3):
        base = ctx if sub is None else sub
        f = dstats(S, cells_, sub)
        point = f(np.arange(len(base)))
        boot = cluster_bootstrap(base, f, B=B, seed=seed)
        o = {"D": {k: point[k] for k in S}, "diff": {}}
        for l in gens:
            for a, b in pairs:
                d = boot[f"{l}|{a}"] - boot[f"{l}|{b}"]
                dp = point[f"{l}|{a}"] - point[f"{l}|{b}"]
                lo, hi = ci(d, dp)
                o["diff"][f"{l}|{a} - {b}"] = [dp, lo, hi]
        if len(gens) > 1:  # mean over generators
            for a, b in pairs:
                d = sum(boot[f"{l}|{a}"] - boot[f"{l}|{b}"] for l in gens) / len(gens)
                dp = float(np.mean([point[f"{l}|{a}"] - point[f"{l}|{b}"] for l in gens]))
                lo, hi = ci(d, dp)
                o["diff"][f"mean|{a} - {b}"] = [dp, lo, hi]
        return o

    pairs = [("M2", "M1"), ("M5", "M1"), ("M5", "M2"), ("M5", "M3"), ("M5", "M4")]
    res["full_vote"] = table(sims, pairs, frontier, cells)
    if [l for l in llms if l not in FAMILY]:
        ow = [l for l in llms if l not in FAMILY]
        res["full_vote_open_weight"] = table({k: v for k, v in sims.items() if k.split("|")[0] in ow}, [("M2", "M1")], ow, cells)
    res["leave_own_family_out"] = table(loo, pairs, frontier, cells)
    # share of generated turns on which the two remaining labelers disagree, and adherence under them
    g = ann[ann.llm.isin(frontier) & (ann.model != "H")]
    dis, adh = {}, {}
    tgt = gen[["conv_id", "turn_idx", "llm", "model", "sample", "target_state"]]
    g = g.merge(tgt, on=["conv_id", "turn_idx", "llm", "model", "sample"])
    for l in frontier:
        r = [x for x in ("claude", "gpt", "gemini") if x != FAMILY[l]]
        gl = g[g.llm == l]
        dis[l] = float((gl[r[0]] != gl[r[1]]).mean())
        m5 = gl[gl.model == "M5"]
        adh[l] = dict(full_vote=float((m5.realized == m5.target_state).mean()),
                      others=float(np.mean([(m5[x] == m5.target_state).mean() for x in r])),
                      own=float((m5[FAMILY[l]] == m5.target_state).mean()))
    res["remaining_labelers_disagree"] = dis
    res["M5_adherence_by_labeler_set"] = adh

    # ---- ESConv without the 100 pilot contexts ----
    if ds == "esconv":
        pil = select_contexts(P, 100)
        keep = ~ix.isin(pd.MultiIndex.from_frame(pil[["conv_id", "turn_idx"]]))
        sub = ctx[keep].reset_index(drop=True)
        S = {k: v[keep] for k, v in sims.items()}
        res["without_pilot"] = table(S, pairs, frontier, eligible_cells(sub, 10), sub=sub)
        res["without_pilot"]["n_contexts"] = int(keep.sum())

    # ---- coherence: paired differences on the first sample of each context ----
    a0 = ann[ann["sample"] == 0]
    hum = a0[a0.model == "H"].set_index(["conv_id", "turn_idx"]).coherence.reindex(ix).to_numpy()
    coh, coh_loo = {}, {}
    for l in llms:
        for m in MODELS:
            a = a0[(a0.llm == l) & (a0.model == m)].set_index(["conv_id", "turn_idx"])
            coh[f"{l}|{m}"] = a.coherence.reindex(ix).to_numpy()
            if l in FAMILY:
                r = [f"coh_{x}" for x in ("claude", "gpt", "gemini") if x != FAMILY[l]]
                coh_loo[f"{l}|{m}"] = a[r].mean(1).reindex(ix).to_numpy()

    def cdiff(C, key_a, vec_b):
        d = C[key_a] - vec_b
        f = lambda idx: {"d": float(np.nanmean(d[idx]))}
        bt = cluster_bootstrap(ctx, f, B=B, seed=11)
        lo, hi = np.nanpercentile(bt.d, [2.5, 97.5])
        return [float(np.nanmean(d)), float(lo), float(hi)]
    res["coherence_mean"] = {k: float(np.nanmean(v)) for k, v in coh.items()} | {"human": float(np.nanmean(hum))}
    res["coherence_diff"] = {}
    for l in llms:
        for b in ("M1", "M2"):
            res["coherence_diff"][f"{l}|M5 - {b}"] = cdiff(coh, f"{l}|M5", coh[f"{l}|{b}"])
        res["coherence_diff"][f"{l}|M5 - human"] = cdiff(coh, f"{l}|M5", hum)
        res["coherence_diff"][f"{l}|M1 - human"] = cdiff(coh, f"{l}|M1", hum)
    res["coherence_diff_leave_own_family_out"] = {f"{l}|M5 - M1": cdiff(coh_loo, f"{l}|M5", coh_loo[f"{l}|M1"]) for l in frontier}
    print(json.dumps(res, indent=1))
    json.dump(res, open(OUT / f"generated_{ds}.json", "w"), indent=1)


if __name__ == "__main__":
    {"ablation": ablation, "cv": cv, "labeler": labeler, "setb": setb}.get(sys.argv[1], lambda: generated(sys.argv[2]))()
