"""Evaluate generated user turns: realized-state fidelity, state adherence, and language quality.

Usage: python src/eval_llm.py <ds> [n_contexts] [llm1,llm2,...]   (n > 100 writes results/<ds>_n<n>)

Steps (each cached under data/generated/):
 1. Realized state of every generated text = majority vote of Claude, GPT and Gemini labelers (the same
    instrument used for ESConv human labels; for AnnoMI it is validated against human labels).
 2. Coherence (1-5, mean of the three judges) and contradiction (majority) for sample 0 of every
    context/variant and for the human reference turn. Judges never see the source of an item.
 3. Conditional/marginal divergence vs human, clustered-bootstrap paired comparisons of M5 against
    M1-M4 and against M6 (the M5 sampler without language generation), per generator LLM.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_stat import load_turns
from generate import fit_state_models, select_contexts
from metrics import ci, cluster_bootstrap, conditional_divergence, eligible_cells, marginal_divergence
from statmodels import STATES, build_prefixes

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "data/generated"
N_MIN_PILOT = 5  # smaller cell threshold for the 100-context pilot (pre-specified)
N_MIN_SCALED = 10  # same threshold as the full-test-set analysis once n > 100 (pre-specified)
MODELS = ["M1", "M2", "M3", "M4", "M5"]


def ann_path(ds, n):
    return GEN / (f"{ds}_annotations_api.parquet" if n <= 100 else f"{ds}_annotations_api_n{n}.parquet")


def prepare(ds, n=100, llms=None):
    turns = load_turns(ds)
    P = build_prefixes(turns)
    ctx = select_contexts(P, n)
    gen = pd.concat([pd.read_json(p, lines=True) for p in sorted(GEN.glob(f"{ds}_*.jsonl"))], ignore_index=True)
    if llms:
        gen = gen[gen.llm.isin(llms)]
    gen = gen.merge(ctx[["conv_id", "turn_idx", "b_prev", "s", "last_couns", "y", "text"]]
                    .rename(columns={"text": "human_text"}), on=["conv_id", "turn_idx"])
    return turns, P, ctx, gen


def annotate(ds, n, ctx, gen):
    """Realized states and judge scores from the Claude/GPT/Gemini majority (src/api_annotate.py generated <ds>)."""
    f = ann_path(ds, n)
    if not f.exists():
        raise SystemExit(f"run: python src/api_annotate.py generated {ds} {n}")
    a = pd.read_parquet(f)
    a = a[a.llm.isin(set(gen.llm) | {"human"})].merge(ctx[["conv_id", "turn_idx"]])
    n_expected = len(gen) + len(ctx)
    if len(a) != n_expected:
        raise SystemExit(f"annotations cover {len(a)} items, expected {n_expected}; re-run api_annotate generated {ds}")
    return a


def language_metrics(df):
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
    E = st.encode(df.text.fillna("").tolist(), batch_size=64, normalize_embeddings=True)
    H = st.encode(df.human_text.tolist(), batch_size=64, normalize_embeddings=True)
    df = df.assign(sim_to_human=(E * H).sum(1), _i=np.arange(len(df)))
    rows = []
    for (llm, m), g in df.groupby(["llm", "model"]):
        toks = [t.lower().split() for t in g.text.fillna("")]
        bigrams = [tuple(t[i:i + 2]) for t in toks for i in range(len(t) - 1)]
        selfsim = [np.mean([E[a] @ E[b] for a, b in combinations(gg._i, 2)]) for _, gg in g.groupby(["conv_id", "turn_idx"]) if len(gg) > 1]
        rows.append(dict(llm=llm, model=m, words=np.mean([len(t) for t in toks]),
                         distinct2=len(set(bigrams)) / max(len(bigrams), 1),
                         within_ctx_selfsim=float(np.mean(selfsim)), sim_to_human=float(g.sim_to_human.mean())))
    return pd.DataFrame(rows)


def main(ds, n=100, llms=None):
    states = STATES[ds]
    turns, P, ctx, gen = prepare(ds, n, llms)
    ann = annotate(ds, n, ctx, gen)
    key = ["conv_id", "turn_idx", "llm", "model", "sample"]
    gen = gen.drop(columns=[c for c in ("realized", "coherence", "p_contradiction") if c in gen]).merge(
        ann[key + ["realized", "coherence", "p_contradiction"]], on=key)
    human_ann = ann[ann.model == "H"].set_index(["conv_id", "turn_idx"])
    ctx = ctx.reset_index(drop=True)
    ctx["y_instr"] = [human_ann.loc[(r.conv_id, r.turn_idx), "realized"] for r in ctx.itertuples()]
    models, m5_name = fit_state_models(ds, P)
    m6 = models["M5"].predict_proba(ctx)

    # realized-state count matrices aligned to ctx rows
    def counts(llm, m, col="realized"):
        g = gen[(gen.llm == llm) & (gen.model == m)]
        c = pd.crosstab([g.conv_id, g.turn_idx], g[col]).reindex(columns=states, fill_value=0)
        return c.reindex(pd.MultiIndex.from_frame(ctx[["conv_id", "turn_idx"]]), fill_value=0).to_numpy(float) + 1e-9

    llms = sorted(gen.llm.unique())
    cells = eligible_cells(ctx, N_MIN_PILOT if n <= 100 else N_MIN_SCALED)
    sims = {f"{l}|{m}": counts(l, m) for l in llms for m in MODELS}
    sims_target = {f"{l}|{m}": counts(l, m, "target_state") for l in llms for m in ("M3", "M4", "M5")}
    sims["sampler|M6"] = m6

    def stats(idx, label="y"):
        Pi = ctx.iloc[idx].reset_index(drop=True).assign(y=lambda d: d[label])
        return {k: conditional_divergence(Pi, S[idx], states, cells)[0] for k, S in sims.items()}

    rows, diffs = [], []
    for label, tag in (("y", "gold"), ("y_instr", "instrument_matched")):
        if ds == "esconv" and tag == "instrument_matched":
            continue  # ESConv human labels already come from the same instrument
        point = stats(np.arange(len(ctx)), label)
        boot = cluster_bootstrap(ctx, lambda i: stats(i, label), B=1000, seed=3)
        Pl = ctx.assign(y=ctx[label])
        for k, S in sims.items():
            lo, hi = ci(boot[k], point[k])
            rows.append(dict(reference=tag, sim=k, D_cond=point[k], D_lo=max(lo, 0), D_hi=hi,
                             D_marg=marginal_divergence(Pl, S, states),
                             **{f"share_{s}": float((S / S.sum(1, keepdims=True))[:, j].mean()) for j, s in enumerate(states)}))
        for l in llms:
            for other in ["M1", "M2", "M3", "M4", "M6"]:
                ok = f"sampler|M6" if other == "M6" else f"{l}|{other}"
                d = boot[f"{l}|M5"] - boot[ok]
                dp = point[f"{l}|M5"] - point[ok]
                lo, hi = ci(d, dp)
                diffs.append(dict(reference=tag, llm=l, comparison=f"M5 - {other}", diff=dp, lo=lo, hi=hi, p_boot_ge0=float((d >= 0).mean())))
    fid = pd.DataFrame(rows)
    diffs = pd.DataFrame(diffs)
    hd = pd.get_dummies(ctx.y).reindex(columns=states, fill_value=0).mean().to_dict()

    # adherence, persistence/reversal (one step), language quality
    ctl = gen[gen.target_state.notna()]
    adher = ctl.assign(ok=ctl.realized == ctl.target_state).groupby(["llm", "model"]).ok.mean().rename("adherence")
    adher_by_state = ctl.assign(ok=ctl.realized == ctl.target_state).groupby(["llm", "target_state"]).ok.agg(["mean", "size"])
    rev_pairs = {("change", "sustain"), ("sustain", "change"), ("accept", "resist"), ("resist", "accept")}
    step = gen.assign(persist=gen.realized == gen.b_prev,
                      reversal=[(a, b) in rev_pairs for a, b in zip(gen.b_prev, gen.realized)])
    hum = ctx.assign(persist=ctx.y == ctx.b_prev, reversal=[(a, b) in rev_pairs for a, b in zip(ctx.b_prev, ctx.y)])
    stepstats = step.groupby(["llm", "model"])[["persist", "reversal"]].mean()
    stepstats.loc[("human", "H"), :] = hum[["persist", "reversal"]].mean().to_numpy()
    judge = ann.groupby(["llm", "model"])[["coherence", "p_contradiction"]].mean()
    lang = language_metrics(gen).set_index(["llm", "model"])
    quality = judge.join(stepstats, how="outer").join(lang, how="left").join(adher, how="left")

    out = ROOT / "results" / (ds if n <= 100 else f"{ds}_n{n}")
    out.mkdir(parents=True, exist_ok=True)
    fid.to_csv(out / "llm_fidelity.csv", index=False)
    diffs.to_csv(out / "llm_diffs.csv", index=False)
    quality.to_csv(out / "llm_quality.csv")
    adher_by_state.to_csv(out / "llm_adherence_by_state.csv")
    # labeler agreement with gold on these human references (AnnoMI only meaningful)
    meta = dict(n_contexts=len(ctx), n_convs=int(ctx.conv_id.nunique()), n_cells=len(cells),
                cell_coverage=float(ctx.set_index(["b_prev", "s"]).index.isin(cells).mean()),
                m5_name=m5_name, human_dist=hd, n_texts=len(gen),
                empty_texts=int((gen.text.fillna("").str.len() == 0).sum()))
    if ds == "annomi":
        meta["labeler_acc_on_context_refs"] = float((ctx.y == ctx.y_instr).mean())
    json.dump(meta, open(out / "llm_meta.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(json.dumps(meta, indent=1))
    print(fid.round(4).to_string(index=False)); print(diffs.round(4).to_string(index=False))
    print(quality.round(3).to_string()); print(adher_by_state.round(3).to_string())


if __name__ == "__main__":
    # python src/eval_llm.py <ds> [n_contexts] [llm1,llm2,...]
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100,
         sys.argv[3].split(",") if len(sys.argv) > 3 else None)
