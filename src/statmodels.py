"""Behavioral state samplers (M3-M6) and the prefix feature table they share.

Every model exposes fit(prefixes) / predict_proba(prefixes) -> (n, K) array whose
columns follow STATES[dataset]. Prefix features use only information available
before the user turn being predicted: previous user states, the immediately
preceding counselor strategy, the user-turn index, the topic, and (optionally)
embeddings of the last counselor and last user utterance.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

STATES = {
    "annomi": ["change", "neutral", "sustain"],
    "esconv": ["accept", "disclose", "neutral", "resist"],
}


def pos_bin(k):
    return "0" if k == 0 else "1-2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+"


def build_prefixes(turns, state_col="state"):
    """One row per user turn with the conditioning variables for predicting its state."""
    rows = []
    for cid, g in turns.sort_values(["conv_id", "turn_idx"]).groupby("conv_id", sort=False):
        prev_states, last_couns, last_user, k = [], None, None, 0
        prev_role, prev_strat = None, None
        for r in g.itertuples():
            if r.role == "counselor":
                last_couns, prev_role, prev_strat = r.text, "counselor", r.strategy
                continue
            rows.append(dict(
                conv_id=cid, turn_idx=r.turn_idx, split=r.split, topic=r.topic,
                b_prev=prev_states[-1] if prev_states else "START",
                b_prev2=prev_states[-2] if len(prev_states) > 1 else "START",
                s=prev_strat if prev_role == "counselor" and prev_strat else "NONE",
                pos=pos_bin(k), k=k, last_couns=last_couns or "", last_user=last_user or "",
                text=r.text, y=getattr(r, state_col)))
            prev_states.append(getattr(r, state_col))
            last_user, prev_role, k = r.text, "user", k + 1
    return pd.DataFrame(rows)


class Global:
    """M3: marginal state frequencies."""
    name = "M3_global"

    def __init__(self, states, alpha=1.0):
        self.states, self.alpha = states, alpha

    def fit(self, P):
        c = P.y.value_counts().reindex(self.states, fill_value=0).to_numpy() + self.alpha
        self.p = c / c.sum()
        return self

    def predict_proba(self, P):
        return np.tile(self.p, (len(P), 1))


class Markov:
    """M4: first-order transition P(B_t | B_{t-1}) with Dirichlet smoothing toward the marginal."""
    name = "M4_markov"

    def __init__(self, states, alpha=1.0):
        self.states, self.alpha = states, alpha

    def fit(self, P):
        marg = Global(self.states).fit(P).p
        self.table = {}
        for prev, g in P.groupby("b_prev"):
            c = g.y.value_counts().reindex(self.states, fill_value=0).to_numpy()
            self.table[prev] = (c + self.alpha * len(self.states) * marg) / (c.sum() + self.alpha * len(self.states))
        self.marg = marg
        return self

    def predict_proba(self, P):
        return np.vstack([self.table.get(b, self.marg) for b in P.b_prev])


class Conditional:
    """M5/M6: regularized multinomial logistic regression on prefix features.

    feats: categorical columns; interactions: pairs of categorical columns crossed;
    emb: optional (n, d) embedding matrix aligned to P supplied via emb_fn(P).
    """

    def __init__(self, states, feats=("b_prev", "s", "pos"), interactions=(("b_prev", "s"),),
                 C=1.0, emb_fn=None, name="M5_conditional"):
        self.states, self.feats, self.inter, self.C, self.emb_fn, self.name = states, list(feats), list(interactions), C, emb_fn, name

    def _cat(self, P):
        X = P[self.feats].astype(str).copy()
        for a, b in self.inter:
            X[f"{a}*{b}"] = P[a].astype(str) + "|" + P[b].astype(str)
        return X

    def _design(self, P, fit=False):
        X = self._cat(P)
        if fit:
            self.enc = OneHotEncoder(handle_unknown="ignore", min_frequency=3).fit(X)
        Z = self.enc.transform(X).toarray()
        if self.emb_fn is not None:
            Z = np.hstack([Z, self.emb_fn(P)])
        return Z

    def fit(self, P):
        self.clf = LogisticRegression(C=self.C, max_iter=5000).fit(self._design(P, fit=True), P.y)
        assert list(self.clf.classes_) == self.states, self.clf.classes_
        return self

    def predict_proba(self, P):
        return self.clf.predict_proba(self._design(P))


def sample_states(proba, states, n, rng):
    """Draw n states per prefix row; returns (rows, n) array of state names."""
    cum = proba.cumsum(1)
    u = rng.random((len(proba), n))
    idx = (u[:, :, None] > cum[:, None, :]).sum(-1)
    return np.asarray(states)[np.minimum(idx, len(states) - 1)]
