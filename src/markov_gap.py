"""How large is the M4-M5 gap relative to what each design can resolve? (state models only, no text)
Writes results/markov_gap/summary.json"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from eval_stat import load_turns
from generate import fit_state_models, select_contexts
from metrics import ci, cluster_bootstrap, conditional_divergence, eligible_cells
from statmodels import STATES, build_prefixes, sample_states
ROOT = Path(__file__).resolve().parents[1]; out = {}
for ds, n, nmin in (("annomi", 100, 5), ("esconv", 500, 10)):
    P = build_prefixes(load_turns(ds)); ms, _ = fit_state_models(ds, P); st = STATES[ds]
    ctx = select_contexts(P, n).reset_index(drop=True); cells = eligible_cells(ctx, nmin)
    p = {m: ms[m].predict_proba(ctx) for m in ("M4", "M5")}
    f = lambda Q, S: conditional_divergence(Q, S, st, cells)[0]
    stat = lambda i: {"g": f(ctx.iloc[i].reset_index(drop=True), p["M4"][i]) - f(ctx.iloc[i].reset_index(drop=True), p["M5"][i])}
    pt = stat(np.arange(len(ctx)))["g"]; b = cluster_bootstrap(ctx, stat, B=300, seed=3)["g"]
    rng = np.random.default_rng(1); one = np.eye(len(st)); gaps = []
    for _ in range(300):  # re-draw the two states per context, perfect realization
        S = {m: np.stack([one[[st.index(x) for x in row]].sum(0) for row in sample_states(p[m], st, 2, rng)]) + 1e-9 for m in p}
        gaps.append(f(ctx, S["M4"]) - f(ctx, S["M5"]))
    out[ds] = dict(n=n, D_M4=f(ctx, p["M4"]), D_M5=f(ctx, p["M5"]), gap=pt, gap_ci=[float(x) for x in ci(b, pt)],
                   gap_with_two_draws_mean=float(np.mean(gaps)), gap_with_two_draws_sd=float(np.std(gaps)), share_draws_M5_better=float(np.mean(np.array(gaps) > 0)))
d = ROOT / "results/markov_gap"; d.mkdir(exist_ok=True); json.dump(out, open(d / "summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
