"""Fit and evaluate the statistical state models (M3, M4, M5, M6) on held-out conversations.

Usage: python src/eval_stat.py annomi|esconv

Protocol: hyperparameters are chosen by validation log loss with models fit on train;
the chosen configuration is refit on train+val (the development set) and evaluated once
on test. M6 is the M5 state model used as a pure predictor (no language generation);
its sampling distribution is identical to M5's, so M5-vs-M6 differences only appear
after LLM realization (see eval_llm.py).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from metrics import (ci, cluster_bootstrap, conditional_divergence, eligible_cells,
                     log_loss_brier, marginal_divergence, noise_floor)
from statmodels import STATES, Conditional, Global, Markov, build_prefixes, sample_states

ROOT = Path(__file__).resolve().parents[1]
N_MIN = 10  # minimum human test observations for a (B_prev, S) cell to enter D


def load_turns(ds, labels=None):
    t = pd.read_parquet(ROOT / "data/processed" / f"{ds}_turns.parquet")
    if ds == "esconv":
        lab = pd.read_parquet(labels or ROOT / "data/labels/esconv_user_states.parquet")
        t = t.merge(lab[["conv_id", "turn_idx", "label"]], on=["conv_id", "turn_idx"], how="left")
        t["state"] = t.label
        keep = t[t.role == "user"].groupby("conv_id").state.apply(lambda s: s.notna().all())
        t = t[t.conv_id.isin(keep[keep].index)]
    return t


def embedder(P_all, ds):
    """PCA-reduced sentence embeddings of the last counselor and last user utterance."""
    cache = ROOT / "data/processed" / f"{ds}_prefix_emb.npz"
    E = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        E = dict(zip(z["keys"], z["vals"]))
    missing = sorted((set(P_all.last_couns) | set(P_all.last_user)) - set(E))
    if missing:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")
        vals = m.encode(missing, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        E.update(zip(missing, vals))
        np.savez(cache, keys=np.array(list(E), dtype=object), vals=np.vstack(list(E.values())))
    from sklearn.decomposition import PCA
    dev = P_all[P_all.split != "test"]
    pc = {c: PCA(16, random_state=0).fit(np.vstack([E[t] for t in dev[c]])) for c in ("last_couns", "last_user")}
    return lambda P: np.hstack([pc[c].transform(np.vstack([E[t] for t in P[c]])) for c in ("last_couns", "last_user")])


def candidates(states, emb_fn):
    out = [Global(states, a) for a in (0.5, 1.0)]
    out += [Markov(states, a) for a in (0.1, 0.5, 1.0, 2.0)]
    for C in (0.03, 0.1, 0.3, 1.0, 3.0):
        out.append(Conditional(states, C=C, name="M5_conditional"))
        out.append(Conditional(states, feats=("b_prev", "b_prev2", "s", "pos", "topic"), C=C, name="M5_conditional_rich"))
        out.append(Conditional(states, C=C, emb_fn=emb_fn, name="M5_conditional_text"))
    return out


def rollout_stats(P, proba_fn, states, rng, n_rep=200):
    """Simulate full user-state sequences given the real counselor strategy sequence."""
    rows = []
    for cid, g in P.groupby("conv_id", sort=False):
        g = g.sort_values("k")
        seqs = np.empty((n_rep, len(g)), dtype=object)
        prev = np.array(["START"] * n_rep, dtype=object)
        prev2 = prev.copy()
        for j, r in enumerate(g.itertuples()):
            Q = pd.DataFrame({"b_prev": prev, "b_prev2": prev2, "s": r.s, "pos": r.pos, "topic": r.topic})
            seqs[:, j] = sample_states(proba_fn(Q), states, 1, rng)[:, 0]
            prev2, prev = prev, seqs[:, j]
        rows.append(seqs)
    return rows


def seq_summary(seqs_list, states):
    pers, rev, n_tr, ent_rows = 0, 0, 0, []
    trans = pd.DataFrame(0.0, index=states, columns=states)
    for S in seqs_list:
        for a, b in zip(S[:, :-1].ravel(), S[:, 1:].ravel()):
            trans.loc[a, b] += 1
    T = trans.to_numpy()
    n = T.sum()
    persistence = np.trace(T) / n
    rowp = T / T.sum(1, keepdims=True)
    ent = float(np.sum(T.sum(1) / n * -np.nansum(np.where(rowp > 0, rowp * np.log2(rowp), 0), 1)))
    res = {"persistence": persistence, "transition_entropy_bits": ent}
    if "change" in states:
        res["reversal_rate"] = (trans.loc["change", "sustain"] + trans.loc["sustain", "change"]) / n
    if "resist" in states:
        res["reversal_rate"] = (trans.loc["accept", "resist"] + trans.loc["resist", "accept"]) / n
    res.update({f"prev_{s}": float(sum((S == s).sum() for S in seqs_list) / sum(S.size for S in seqs_list)) for s in states})
    return res


def main(ds, labels=None, tag=None):
    states = STATES[ds]
    turns = load_turns(ds, labels)
    P_all = build_prefixes(turns)
    emb_fn = embedder(P_all, ds)
    tr, va, te = (P_all[P_all.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    dev = pd.concat([tr, va], ignore_index=True)

    # --- tuning on validation ---
    tune = []
    for m in candidates(states, emb_fn):
        m.fit(tr)
        ll, br = log_loss_brier(va, m.predict_proba(va), states)
        hp = getattr(m, "C", getattr(m, "alpha", None))
        tune.append(dict(model=m.name, hp=hp, val_logloss=ll, val_brier=br, obj=m))
    tune = pd.DataFrame(tune)
    best = tune.loc[tune.groupby("model").val_logloss.idxmin()]
    print(tune.drop(columns="obj").to_string(index=False))

    # --- refit on dev, evaluate on test ---
    models = {}
    for r in best.itertuples():
        models[r.model] = r.obj.fit(dev)
    cells = eligible_cells(te, N_MIN)
    proba = {k: m.predict_proba(te) for k, m in models.items()}
    # M5 primary = the conditional variant with best validation log loss among the M5 family
    m5_family = best[best.model.str.startswith("M5")]
    m5_primary = m5_family.loc[m5_family.val_logloss.idxmin(), "model"]
    if os.environ.get("M5_PRIMARY"):  # sensitivity: report a named variant as primary
        m5_primary = os.environ["M5_PRIMARY"]

    def stats(idx):
        Pi = te.iloc[idx].reset_index(drop=True)
        out = {}
        for k, pr in proba.items():
            out[f"D|{k}"] = conditional_divergence(Pi, pr[idx], states, cells)[0]
        return out

    point = stats(np.arange(len(te)))
    boot = cluster_bootstrap(te, stats, B=2000, seed=1)
    summary = []
    for k, pr in proba.items():
        ll, br = log_loss_brier(te, pr, states)
        D, per = conditional_divergence(te, pr, states, cells)
        lo, hi = ci(boot[f"D|{k}"], D)
        summary.append(dict(model=k, D_cond=D, D_lo=max(lo, 0), D_hi=hi, D_floor=noise_floor(te, pr, states, cells),
                            D_marg=marginal_divergence(te, pr, states),
                            test_logloss=ll, test_brier=br,
                            hp=float(best.set_index("model").hp[k])))
    summary = pd.DataFrame(summary).sort_values("D_cond")
    diffs = []
    for k in proba:
        if k == m5_primary:
            continue
        d = boot[f"D|{m5_primary}"] - boot[f"D|{k}"]
        dp = point[f"D|{m5_primary}"] - point[f"D|{k}"]
        lo, hi = ci(d, dp)
        diffs.append(dict(comparison=f"{m5_primary} - {k}", diff=dp,
                          lo=lo, hi=hi, p_boot_ge0=float((d >= 0).mean())))
    diffs = pd.DataFrame(diffs)

    # --- rollouts (models that do not need simulated text) ---
    rng = np.random.default_rng(7)
    roll = {"human": seq_summary([np.array(g.sort_values("k").y.to_numpy(), dtype=object)[None, :]
                                  for _, g in te.groupby("conv_id")], states)}
    for k, m in models.items():
        if k.endswith("_text"):
            continue
        roll[k] = seq_summary(rollout_stats(te, m.predict_proba, states, rng), states)
    roll = pd.DataFrame(roll).T

    out = ROOT / "results" / (f"{ds}_{tag}" if tag else ds)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "stat_summary.csv", index=False)
    diffs.to_csv(out / "stat_diffs.csv", index=False)
    roll.to_csv(out / "rollout_stats.csv")
    tune.drop(columns="obj").to_csv(out / "tuning.csv", index=False)
    meta = dict(n_test_prefixes=len(te), n_test_convs=te.conv_id.nunique(), n_cells=len(cells),
                cell_coverage=float(te.set_index(["b_prev", "s"]).index.isin(cells).mean()),
                m5_primary=m5_primary, human_test_dist=te.y.value_counts(normalize=True).to_dict())
    json.dump(meta, open(out / "stat_meta.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(json.dumps(meta, indent=1)); print(summary.to_string(index=False)); print(diffs.to_string(index=False)); print(roll.round(3).to_string())


if __name__ == "__main__":
    # optional: <labels.parquet> <tag> for a sensitivity run written to results/<ds>_<tag>
    main(sys.argv[1], *(sys.argv[2:4]))
