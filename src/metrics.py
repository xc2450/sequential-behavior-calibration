"""Fidelity metrics and conversation-clustered bootstrap."""
import numpy as np
import pandas as pd


def jsd(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(np.where(a > 0, a * np.log2(a / b), 0.0))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def eligible_cells(P, n_min=10, keys=("b_prev", "s")):
    """Conditioning cells with adequate human support, fixed once on the full evaluation set."""
    c = P.groupby(list(keys)).size()
    return [k for k, v in c.items() if v >= n_min]


def conditional_divergence(P, sim_counts, states, cells, keys=("b_prev", "s"), alpha=0.5):
    """D = sum_cells w * JSD(P_human(.|cell), P_sim(.|cell)).

    P: prefix rows with human label y. sim_counts: (n, K) simulated state mass per row
    (a probability vector for analytic samplers, or counts of classified generations).
    Both distributions get additive smoothing alpha; w is the human count share.
    """
    key = pd.MultiIndex.from_frame(P[list(keys)].astype(str))
    H = pd.get_dummies(P.y).reindex(columns=states, fill_value=0).to_numpy(float)
    S = np.asarray(sim_counts, float)
    S = S / S.sum(1, keepdims=True)  # every prefix contributes equally regardless of sample count
    total, wsum, per = 0.0, 0.0, {}
    for cell in cells:
        m = key.isin([tuple(map(str, cell))])
        n = m.sum()
        if n == 0:
            continue
        d = jsd(H[m].sum(0) + alpha, S[m].sum(0) + alpha)
        per[cell] = (n, d)
        total += n * d
        wsum += n
    return total / wsum, per


def marginal_divergence(P, sim_counts, states, alpha=0.5):
    H = pd.get_dummies(P.y).reindex(columns=states, fill_value=0).to_numpy(float).sum(0)
    S = np.asarray(sim_counts, float)
    S = (S / S.sum(1, keepdims=True)).sum(0)
    return jsd(H + alpha, S + alpha)


def log_loss_brier(P, proba, states, eps=1e-6):
    Y = pd.get_dummies(P.y).reindex(columns=states, fill_value=0).to_numpy(float)
    pr = np.clip(proba, eps, 1)
    pr = pr / pr.sum(1, keepdims=True)
    return float(-(Y * np.log(pr)).sum(1).mean()), float(((pr - Y) ** 2).sum(1).mean())


def cluster_bootstrap(P, stat_fn, B=2000, seed=0):
    """Resample whole conversations; stat_fn(index_array) -> dict of scalars."""
    rng = np.random.default_rng(seed)
    groups = P.groupby("conv_id").indices
    ids = list(groups)
    out = []
    for _ in range(B):
        pick = rng.choice(len(ids), len(ids), replace=True)
        idx = np.concatenate([groups[ids[i]] for i in pick])
        out.append(stat_fn(idx))
    return pd.DataFrame(out)


def ci(series, point, level=0.95):
    """Bias-shifted percentile interval. Resampling conversations with replacement inflates
    plug-in divergences (duplicated conversations add sampling noise), so the raw percentile
    interval can exclude the point estimate; the bootstrap distribution is re-centred on the
    point estimate by subtracting its mean bias. Reflected ('basic') intervals were rejected
    because they collapse when the bias exceeds the spread."""
    s = np.asarray(series, float)
    bias = np.nanmean(s) - point
    lo, hi = np.nanpercentile(s, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return lo - bias, hi - bias


def noise_floor(P, proba, states, cells, n_rep=200, seed=0, **kw):
    """Expected D for a perfectly calibrated simulator: draw 'human' labels from the model's
    own distribution and score the model against them. D minus this floor is excess divergence."""
    rng = np.random.default_rng(seed)
    cum = proba.cumsum(1)
    out = []
    for _ in range(n_rep):
        y = np.asarray(states)[np.minimum((rng.random(len(P))[:, None] > cum).sum(1), len(states) - 1)]
        out.append(conditional_divergence(P.assign(y=y), proba, states, cells, **kw)[0])
    return float(np.mean(out))
