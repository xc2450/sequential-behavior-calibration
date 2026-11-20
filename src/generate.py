"""Generate next-user turns for held-out test prefixes under M1-M5.

Usage: python src/generate.py <ds> <llm_key> [n_contexts] [n_samples]
<llm_key>: a local MLX key (qwen3b, llama3b) or an API key from config/models.json (claude, gpt, gemini).

M1 generic role-play; M2 persona card; M3/M4/M5 = M2 + a behavioral state sampled from the
global / first-order / conditional state model (all fit on train+val, hyperparameters from
results/<ds>/tuning.csv). The simulator only ever sees the dialogue prefix: never the target
user turn, its label, or any later turn. Output is appended to data/generated/<ds>_<llm>.jsonl
(resumable).
"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from codebooks import ANNOMI_STATES, ESCONV_STATES, ROLE
from eval_stat import load_turns
from statmodels import STATES, Conditional, Global, Markov, build_prefixes, sample_states

ROOT = Path(__file__).resolve().parents[1]
CTX_SEED = 11
HIST_TURNS = 10


def fit_state_models(ds, P):
    states = STATES[ds]
    tune = pd.read_csv(ROOT / "results" / ds / "tuning.csv")
    best = tune.loc[tune.groupby("model").val_logloss.idxmin()].set_index("model").hp
    m5_name = tune[tune.model.str.startswith("M5") & ~tune.model.str.endswith("_text")] \
        .sort_values("val_logloss").model.iloc[0]
    dev = P[P.split != "test"]
    rich = m5_name.endswith("_rich")
    m5 = Conditional(states, feats=("b_prev", "b_prev2", "s", "pos", "topic") if rich else ("b_prev", "s", "pos"),
                     C=best[m5_name], name=m5_name)
    return {"M3": Global(states, best["M3_global"]).fit(dev),
            "M4": Markov(states, best["M4_markov"]).fit(dev),
            "M5": m5.fit(dev)}, m5_name


def esconv_eval_half():
    """The fixed half of ESConv conversations (per split) that the first, local labeling pass covered.
    Pilot contexts are always drawn from it so every generator arm sees identical contexts."""
    t = pd.read_parquet(ROOT / "data/processed/esconv_turns.parquet")
    convs = t.drop_duplicates("conv_id")[["conv_id", "split"]]
    return set(convs.groupby("split", group_keys=False).sample(frac=0.5, random_state=5).conv_id)


PILOT_N = 100


def select_contexts(P, n):
    """The first PILOT_N contexts are always the original pilot set; a larger n adds contexts drawn
    from all eligible test prefixes (every test conversation), so earlier generations stay reusable."""
    pool = P[(P.split == "test") & (P.k >= 2) & (P.last_couns != "")]
    te = pool[pool.conv_id.isin(esconv_eval_half())] if pool.conv_id.iloc[0].startswith("E") else pool
    pilot = te.sample(min(PILOT_N, len(te)), random_state=CTX_SEED)
    if n <= PILOT_N:
        return pilot.head(n).sort_values(["conv_id", "turn_idx"])
    rest = pool.drop(pilot.index)
    extra = rest.sample(min(n - PILOT_N, len(rest)), random_state=CTX_SEED + 1)
    return pd.concat([pilot, extra]).sort_values(["conv_id", "turn_idx"])


def history_text(turns, ds, conv_id, turn_idx):
    co, us, _ = ROLE[ds]
    h = turns[(turns.conv_id == conv_id) & (turns.turn_idx < turn_idx)].sort_values("turn_idx").tail(HIST_TURNS)
    clip = lambda s: s if len(s) <= 400 else s[:400] + "..."
    return "\n".join(f"{co if r.role == 'counselor' else us}: {clip(r.text.strip())}" for r in h.itertuples())


def persona(ds, row, turns):
    if ds == "annomi":
        return f"Background: you came to this session about the topic '{row.topic}'."
    c = turns[turns.conv_id == row.conv_id].iloc[0]
    return (f"Background: your problem is '{c.topic}' and the main emotion you feel is {c.quality}. "
            f"In your own words, your situation: \"{c.situation.strip()}\"")


def prompts(ds, variant, row, turns, state=None):
    co, us, setting = ROLE[ds]
    system = f"You are role-playing the {us.lower()} in {setting}. Stay in character as a realistic person."
    if variant != "M1":
        system += " " + persona(ds, row, turns)
    style = "a typical spoken turn (often one or two sentences)" if ds == "annomi" else "a typical chat message"
    user = (f"Conversation so far:\n{history_text(turns, ds, row.conv_id, row.turn_idx)}\n\n"
            f"Write the {us}'s next turn only, as long as {style}.")
    if state is not None:
        d = (ANNOMI_STATES if ds == "annomi" else ESCONV_STATES)[state]
        user += f"\nIn this turn the {us.lower()}'s behavior must be: {d.split(': ', 1)[1]}"
    user += f"\nReply with the turn text only, without a '{us}:' prefix or any commentary."
    return system, user


def clean(text, ds):
    co, us, _ = ROLE[ds]
    t = text.strip().strip('"').strip()
    for p in (f"{us}:", f"{us.lower()}:", "**" + us + ":**"):
        if t.startswith(p):
            t = t[len(p):].strip()
    t = t.split(f"\n{co}:")[0].split("\n\n")[0].strip().strip('"').strip()
    return t


if __name__ == "__main__":
    ds, key = sys.argv[1], sys.argv[2]
    n_ctx = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    n_s = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    turns = load_turns(ds)
    P = build_prefixes(turns)
    models, m5_name = fit_state_models(ds, P)
    ctx = select_contexts(P, n_ctx)
    rng = np.random.default_rng(zlib.crc32(f"{ds}-states".encode()))
    # states are sampled once per context and shared by both LLMs (paired design)
    sampled = {m: sample_states(models[m].predict_proba(ctx), STATES[ds], n_s, rng) for m in ("M3", "M4", "M5")}

    out = ROOT / "data/generated" / f"{ds}_{key}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(d["conv_id"], d["turn_idx"], d["model"], d["sample"]) for d in map(json.loads, open(out))}
    jobs = []
    for ci, row in enumerate(ctx.itertuples()):
        for variant in ("M1", "M2", "M3", "M4", "M5"):
            for j in range(n_s):
                if (row.conv_id, row.turn_idx, variant, j) in done:
                    continue
                state = None if variant in ("M1", "M2") else sampled[variant][ci, j]
                jobs.append((row, variant, j, state, *prompts(ds, variant, row, turns, state)))
    rec = lambda row, variant, j, state, raw: dict(
        dataset=ds, llm=key, conv_id=row.conv_id, turn_idx=int(row.turn_idx), model=variant, sample=j,
        target_state=state, m5_name=m5_name, text=clean(raw or "", ds), raw=raw)
    from api_llm import CONFIG
    if key in CONFIG:  # API generator: concurrent, cached; the tag keeps repeated samples distinct
        from api_llm import APIModel
        lm = APIModel(key)
        for start in range(0, len(jobs), 100):
            chunk = jobs[start:start + 100]
            outs = [None] * len(chunk)
            from concurrent.futures import ThreadPoolExecutor
            def one(i):
                row, variant, j, state, system, user = chunk[i]
                try:
                    return lm.chat(system, user, max_tokens=4000, tag=f"gen|{row.conv_id}|{row.turn_idx}|{variant}|{j}")
                except Exception as e:
                    print(f"failed {row.conv_id} {variant} {j}: {type(e).__name__}: {str(e)[:150]}", flush=True)
            with ThreadPoolExecutor(lm.workers) as ex:
                outs = list(ex.map(one, range(len(chunk))))
            with open(out, "a") as f:
                for (row, variant, j, state, _, _), raw in zip(chunk, outs):
                    if raw is not None:
                        f.write(json.dumps(rec(row, variant, j, state, raw)) + "\n")
            print(min(start + 100, len(jobs)), len(jobs), flush=True)
    else:
        from llm import LM
        lm = LM(key)
        with open(out, "a") as f:
            for i, (row, variant, j, state, system, user) in enumerate(jobs):
                seed = zlib.crc32(f"{ds}|{key}|{row.conv_id}|{row.turn_idx}|{variant}|{j}".encode())
                f.write(json.dumps(rec(row, variant, j, state, lm.generate(system, user, seed=seed))) + "\n")
                f.flush()
                if i % 50 == 0:
                    print(i, len(jobs), flush=True)
