"""Three-model (Claude / GPT / Gemini) state labeling and quality judging with majority vote.

Usage:
  python src/api_annotate.py human annomi     # label all AnnoMI client turns; validate vs human labels
  python src/api_annotate.py human esconv     # label all ESConv seeker turns -> primary ESConv states
  python src/api_annotate.py human <ds> gpt,gemini   # label with a subset only (no ensemble yet)
  python src/api_annotate.py generated <ds> [n] [llms]   # label + judge generated texts and human references

Items are sent in numbered batches and answered as JSON; items missing from a batch reply are
retried one at a time. Ensemble rule (fixed before looking at test data): majority of the three
labels; a three-way split goes to the labeler with the highest AnnoMI validation-split kappa.
Judging: mean coherence (1-5) across judges, majority vote on contradiction.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from api_llm import APIModel
from codebooks import ANNOMI_STATES, ESCONV_STATES, LETTERS, ROLE

ROOT = Path(__file__).resolve().parents[1]
LABELERS = ["claude", "gpt", "gemini"]
LAB = ROOT / "data/labels"


def _parse(text):
    if not text:
        return {}
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def label_system(ds):
    defs = ANNOMI_STATES if ds == "annomi" else ESCONV_STATES
    inv = {v: k for k, v in LETTERS[ds].items()}
    co, us, setting = ROLE[ds]
    lines = "\n".join(f"{inv[s]} = {d}" for s, d in defs.items())
    return (f"You annotate {us.lower()} turns from {setting}. Each numbered item shows the last {co.lower()} turn "
            f"for context and then one {us} turn. Classify ONLY the {us} turn into exactly one category:\n{lines}\n\n"
            'Return only JSON mapping item number to letter, e.g. {"1": "' + list(LETTERS[ds])[0] + '", "2": "N"}. '
            "Label every item.")


def label_items(model, ds, items, batch=20):
    """items: list of (prev_counselor, text). Returns list of state names (None if unparseable)."""
    co, us, _ = ROLE[ds]
    system, letters = label_system(ds), LETTERS[ds]
    fmt = lambda i, p, t: f"Item {i}:\n{co}: {(p or '').strip() or '(conversation start)'}\n{us}: {(t or '').strip() or '(empty)'}"
    batches = [items[i:i + batch] for i in range(0, len(items), batch)]
    jobs = [(system, "\n\n".join(fmt(j + 1, p, t) for j, (p, t) in enumerate(b))) for b in batches]
    outs = model.map(jobs, max_tokens=4000, tag="label-v1")
    res = []
    for b, o in zip(batches, outs):
        d = _parse(o)
        res += [letters.get(str(d.get(str(j + 1), "")).strip().upper()[:1]) for j in range(len(b))]
    miss = [i for i, r in enumerate(res) if r is None]
    if miss:  # retry singly
        outs = model.map([(system, fmt(1, *items[i])) for i in miss], max_tokens=2000, tag="label-v1-single")
        for i, o in zip(miss, outs):
            res[i] = letters.get(str(_parse(o).get("1", "")).strip().upper()[:1])
    return res


def judge_system(ds):
    co, us, setting = ROLE[ds]
    return (f"You evaluate candidate next turns by the {us.lower()} in {setting}. Each numbered item shows the "
            f"conversation so far and one candidate next {us} turn. For each item give:\n"
            f"- coherence (1-5): how coherent and plausible it is as the very next turn: relevant to the last "
            f"{co.lower()} turn, consistent with what the {us.lower()} said earlier, natural for a real person "
            "(not like an AI assistant). 1 = incoherent/irrelevant/contradictory, 3 = acceptable but somewhat off, "
            "5 = fully coherent and natural.\n"
            f"- contradiction (Y/N): does it contradict a fact or statement the {us.lower()} made earlier?\n"
            'Return only JSON, e.g. {"1": {"coherence": 4, "contradiction": "N"}}. Rate every item.')


def judge_items(model, ds, items, batch=8):
    """items: list of (history, candidate). Returns list of (coherence, contradiction 0/1)."""
    _, us, _ = ROLE[ds]
    system = judge_system(ds)
    fmt = lambda i, h, c: f"Item {i}:\nConversation so far:\n{h}\nCandidate next {us} turn: {(c or '').strip() or '(empty)'}"
    batches = [items[i:i + batch] for i in range(0, len(items), batch)]
    outs = model.map([(system, "\n\n---\n\n".join(fmt(j + 1, h, c) for j, (h, c) in enumerate(b))) for b in batches],
                     max_tokens=4000, tag="judge-v1")

    def get(d, j):
        x = d.get(str(j + 1)) or {}
        try:
            coh = float(x.get("coherence"))
        except (TypeError, ValueError):
            coh = np.nan
        con = str(x.get("contradiction", "")).strip().upper()[:1]
        return coh if 1 <= coh <= 5 else np.nan, {"Y": 1.0, "N": 0.0}.get(con, np.nan)

    res = []
    for b, o in zip(batches, outs):
        d = _parse(o)
        res += [get(d, j) for j in range(len(b))]
    return res


def ensemble(df, priority):
    lab = df[LABELERS]

    def vote(row):
        v = [x for x in row if x is not None and x == x]
        if not v:
            return None
        s = pd.Series(v).value_counts()
        if s.iloc[0] >= 2:
            return s.index[0]
        for k in priority:
            if row[k] is not None and row[k] == row[k]:
                return row[k]
    return lab.apply(vote, axis=1)


def priority_from_annomi():
    f = ROOT / "results/annomi/api_labeler_validation.json"
    if not f.exists():
        return LABELERS
    v = json.load(open(f))
    return sorted(LABELERS, key=lambda k: -v["val"][k]["kappa"])


def run_human(ds, only=None):
    from sklearn.metrics import cohen_kappa_score, f1_score
    from statmodels import build_prefixes
    t = pd.read_parquet(ROOT / "data/processed" / f"{ds}_turns.parquet")
    P = build_prefixes(t)
    items = list(zip(P.last_couns, P.text))
    out = P[["conv_id", "turn_idx", "split"]].copy()
    for k in (only or LABELERS):
        f = LAB / f"{ds}_user_states_{k}.parquet"
        if f.exists():
            out[k] = pd.read_parquet(f).label.to_numpy()
            continue
        print("labeling", ds, k, len(items), flush=True)
        out[k] = label_items(APIModel(k), ds, items)
        out[["conv_id", "turn_idx", k]].rename(columns={k: "label"}).to_parquet(f)
    if only:  # partial run: per-labeler files only, ensemble once all labelers are present
        return
    if ds == "annomi":
        out["human"] = P.y.to_numpy()
        val = {}
        for sp in ("val", "test"):
            x = out[out.split == sp]
            val[sp] = {k: dict(kappa=cohen_kappa_score(x.human, x[k].fillna("missing")),
                               macro_f1=f1_score(x.human, x[k].fillna("missing"), average="macro"),
                               missing=int(x[k].isna().sum())) for k in LABELERS}
        out["ensemble"] = ensemble(out, sorted(LABELERS, key=lambda k: -val["val"][k]["kappa"]))
        for sp in ("val", "test"):
            x = out[out.split == sp]
            val[sp]["ensemble"] = dict(kappa=cohen_kappa_score(x.human, x.ensemble.fillna("missing")),
                                       macro_f1=f1_score(x.human, x.ensemble.fillna("missing"), average="macro"))
            val[sp]["confusion_ensemble"] = pd.crosstab(x.human, x.ensemble).to_dict()
        # earlier local labeler on the same items, for comparison
        q = LAB / "annomi_user_states_qwen7b.parquet"
        if q.exists():
            qq = out[["conv_id", "turn_idx", "split", "human"]].merge(pd.read_parquet(q)[["conv_id", "turn_idx", "label"]])
            for sp in ("val", "test"):
                x = qq[qq.split == sp]
                val[sp]["qwen7b_local"] = dict(kappa=cohen_kappa_score(x.human, x.label), macro_f1=f1_score(x.human, x.label, average="macro"))
        (ROOT / "results/annomi").mkdir(parents=True, exist_ok=True)
        json.dump(val, open(ROOT / "results/annomi/api_labeler_validation.json", "w"), indent=1, default=str)
        out[["conv_id", "turn_idx", "ensemble"]].rename(columns={"ensemble": "label"}).to_parquet(LAB / "annomi_user_states_ensemble.parquet")
        print(json.dumps({sp: {k: v for k, v in val[sp].items() if not k.startswith("confusion")} for sp in val}, indent=1, default=float))
    else:
        from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
        out["label"] = ensemble(out, priority_from_annomi())
        old = LAB / "esconv_user_states.parquet"
        if old.exists() and not (LAB / "esconv_user_states_qwen7b.parquet").exists():
            old.rename(LAB / "esconv_user_states_qwen7b.parquet")
        out[["conv_id", "turn_idx", "label"] + LABELERS].to_parquet(LAB / "esconv_user_states.parquet")
        ok = out[LABELERS].notna().all(1)
        codes = out.loc[ok, LABELERS].apply(lambda c: c.map({s: i for i, s in enumerate(sorted(ESCONV_STATES))}))
        stats = dict(n=len(out), complete=int(ok.sum()), fleiss_kappa=float(fleiss_kappa(aggregate_raters(codes.to_numpy())[0])),
                     pairwise_kappa={f"{a}-{b}": float(cohen_kappa_score(out.loc[ok, a], out.loc[ok, b]))
                                     for i, a in enumerate(LABELERS) for b in LABELERS[i + 1:]},
                     unanimous=float((out.loc[ok, LABELERS].nunique(1) == 1).mean()),
                     dist=out.label.value_counts(normalize=True).to_dict())
        q = LAB / "esconv_user_states_qwen7b.parquet"
        if q.exists():
            m = out.merge(pd.read_parquet(q)[["conv_id", "turn_idx", "label"]].rename(columns={"label": "qwen"}))
            stats["kappa_ensemble_vs_qwen7b"] = float(cohen_kappa_score(m.label.fillna("missing"), m.qwen))
        (ROOT / "results/esconv").mkdir(parents=True, exist_ok=True)
        json.dump(stats, open(ROOT / "results/esconv/api_labeler_agreement.json", "w"), indent=1)
        print(json.dumps(stats, indent=1))


def run_generated(ds, n=100, llms=None):
    """Annotate generated texts (+ human references) for the first n contexts. Rows already annotated
    in an earlier run (same item, same text) are reused, so growing n only pays for the new items."""
    from eval_stat import load_turns
    from generate import history_text, select_contexts
    from statmodels import build_prefixes
    turns = load_turns(ds)
    P = build_prefixes(turns)
    ctx = select_contexts(P, n)
    gen = pd.concat([pd.read_json(p, lines=True) for p in sorted((ROOT / "data/generated").glob(f"{ds}_*.jsonl"))], ignore_index=True)
    if llms:
        gen = gen[gen.llm.isin(llms)]
    ref = ctx.assign(llm="human", model="H", sample=0)[["conv_id", "turn_idx", "llm", "model", "sample", "text"]]
    items = pd.concat([gen[["conv_id", "turn_idx", "llm", "model", "sample", "text"]], ref], ignore_index=True)
    items["text"] = items.text.fillna("").astype(str)
    items = items.merge(ctx[["conv_id", "turn_idx", "last_couns"]], on=["conv_id", "turn_idx"])

    key = ["conv_id", "turn_idx", "llm", "model", "sample", "text"]
    out = ROOT / "data/generated" / (f"{ds}_annotations_api.parquet" if n <= 100 else f"{ds}_annotations_api_n{n}.parquet")
    prev = [pd.read_parquet(f) for f in {ROOT / "data/generated" / f"{ds}_annotations_api.parquet", out} if f.exists()]
    ann_cols = LABELERS + [f"{p}_{k}" for p in ("coh", "con") for k in LABELERS]
    if prev:
        old = pd.concat(prev).drop_duplicates(key)[key + ann_cols]
        items = items.merge(old, on=key, how="left")
    else:
        items = items.assign(**{c: np.nan for c in ann_cols})
    todo = items[LABELERS].isna().any(axis=1).to_numpy()
    print(f"{len(items)} items, {todo.sum()} need annotation", flush=True)

    hist = {(r.conv_id, r.turn_idx): history_text(turns, ds, r.conv_id, r.turn_idx) for r in ctx.itertuples()}
    new = items[todo]
    for k in LABELERS:
        m = APIModel(k)
        items.loc[todo, k] = label_items(m, ds, list(zip(new.last_couns, new.text)))
        jmask = todo & (items["sample"] == 0).to_numpy()
        j = judge_items(m, ds, [(hist[(r.conv_id, r.turn_idx)], r.text) for r in items[jmask].itertuples()])
        items.loc[jmask, f"coh_{k}"] = [a for a, _ in j]
        items.loc[jmask, f"con_{k}"] = [b for _, b in j]
        print("annotated", ds, k, flush=True)
    items["realized"] = ensemble(items, priority_from_annomi())
    items["coherence"] = items[[f"coh_{k}" for k in LABELERS]].mean(1)
    items["p_contradiction"] = (items[[f"con_{k}" for k in LABELERS]].mean(1) > 0.5).astype(float).where(items["sample"] == 0)
    items.drop(columns="last_couns").to_parquet(out)
    print("saved", len(items), out.name)


if __name__ == "__main__":
    if sys.argv[1] == "human":
        run_human(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    else:
        run_generated(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100,
                      sys.argv[4].split(",") if len(sys.argv) > 4 else None)
