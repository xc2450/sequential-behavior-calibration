"""Conversation-level K-fold cross-validation of the state models on all 133 AnnoMI transcripts.

The single 26-conversation test split leaves M5 vs M4 underpowered. Here every transcript is
held out exactly once (5 folds, stratified by MI quality). Inside each fold, hyperparameters are
chosen on an inner validation split of the training conversations (nested), the chosen model is
refit on all training conversations, and out-of-fold predictions are pooled. D and its paired
differences are bootstrapped over all 133 conversations.

Text-embedding variants are left out (they need fold-specific PCA; the generation experiments do
not use them either). Output: results/annomi_cv/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_stat import load_turns
from metrics import ci, cluster_bootstrap, conditional_divergence, eligible_cells, log_loss_brier, noise_floor
from statmodels import STATES, Conditional, Global, Markov, build_prefixes

ROOT = Path(__file__).resolve().parents[1]
K, SEED = 5, 20261103


def folds(P):
    conv = P.drop_duplicates("conv_id")[["conv_id"]].merge(
        pd.read_parquet(ROOT / "data/processed/annomi_turns.parquet").drop_duplicates("conv_id")[["conv_id", "quality"]])
    rng = np.random.default_rng(SEED)
    f = {}
    for _, g in conv.groupby("quality"):
        ids = g.conv_id.to_numpy().copy()
        rng.shuffle(ids)
        for i, c in enumerate(ids):
            f[c] = i % K
    return P.conv_id.map(f).to_numpy()


def families(states):
    return {
        "M3_global": [Global(states, a) for a in (0.5, 1.0)],
        "M4_markov": [Markov(states, a) for a in (0.1, 0.5, 1.0, 2.0)],
        "M5_conditional": [Conditional(states, C=C) for C in (0.03, 0.1, 0.3, 1.0, 3.0)],
        "M5_conditional_rich": [Conditional(states, feats=("b_prev", "b_prev2", "s", "pos", "topic"), C=C,
                                            name="M5_conditional_rich") for C in (0.03, 0.1, 0.3, 1.0, 3.0)],
    }


def main():
    states = STATES["annomi"]
    P = build_prefixes(load_turns("annomi")).reset_index(drop=True)
    fold = folds(P)
    oof = {name: np.zeros((len(P), len(states))) for name in families(states)}
    chosen = []
    rng = np.random.default_rng(SEED + 1)
    for k in range(K):
        tr, te = P[fold != k], P[fold == k]
        convs = tr.conv_id.unique().copy()
        rng.shuffle(convs)
        inner_val = set(convs[: len(convs) // 4])
        itr, iva = tr[~tr.conv_id.isin(inner_val)], tr[tr.conv_id.isin(inner_val)]
        for name, cands in families(states).items():
            scores = [log_loss_brier(iva, m.fit(itr).predict_proba(iva), states)[0] for m in cands]
            best = cands[int(np.argmin(scores))]
            oof[name][te.index] = best.fit(tr).predict_proba(te)
            chosen.append(dict(fold=k, model=name, hp=getattr(best, "C", getattr(best, "alpha", None))))

    m5 = "M5_conditional_rich" if log_loss_brier(P, oof["M5_conditional_rich"], states)[0] <= \
        log_loss_brier(P, oof["M5_conditional"], states)[0] else "M5_conditional"
    cells = eligible_cells(P, 10)

    def stats(idx):
        Pi = P.iloc[idx].reset_index(drop=True)
        return {n: conditional_divergence(Pi, pr[idx], states, cells)[0] for n, pr in oof.items()}

    point = stats(np.arange(len(P)))
    boot = cluster_bootstrap(P, stats, B=2000, seed=5)
    summary, diffs = [], []
    for n, pr in oof.items():
        lo, hi = ci(boot[n], point[n])
        ll, br = log_loss_brier(P, pr, states)
        summary.append(dict(model=n, D_cond=point[n], D_lo=max(lo, 0), D_hi=hi,
                            D_floor=noise_floor(P, pr, states, cells), oof_logloss=ll, oof_brier=br))
        if n != m5:
            d = boot[m5] - boot[n]
            dp = point[m5] - point[n]
            lo, hi = ci(d, dp)
            diffs.append(dict(comparison=f"{m5} - {n}", diff=dp, lo=lo, hi=hi, p_boot_ge0=float((d >= 0).mean())))
    out = ROOT / "results/annomi_cv"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).sort_values("D_cond").to_csv(out / "cv_summary.csv", index=False)
    pd.DataFrame(diffs).to_csv(out / "cv_diffs.csv", index=False)
    pd.DataFrame(chosen).to_csv(out / "cv_chosen_hp.csv", index=False)
    json.dump(dict(k=K, n_prefixes=len(P), n_convs=int(P.conv_id.nunique()), n_cells=len(cells),
                   cell_coverage=float(P.set_index(["b_prev", "s"]).index.isin(cells).mean()), m5_primary=m5),
              open(out / "cv_meta.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(summary).sort_values("D_cond").round(5).to_string(index=False))
    print(pd.DataFrame(diffs).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
