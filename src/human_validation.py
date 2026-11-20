"""Paper-level analysis of the returned human annotations (no adjudication required).

Compares the LLM labels with each annotator separately (unbiased, unlike agreed-items-only scoring),
reports inter-annotator agreement as the reference, and summarizes the blinded generated-text ratings
per annotator. Item B169 is excluded for annotator A, whose copy had a corrupted candidate text.

Usage: .venv/bin/python src/human_validation.py
Writes results/human_validation/{summary.json, tables.xlsx}.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "annotation/package"
OUT = ROOT / "results/human_validation"
B, SEED = 2000, 11
EXCLUDE_A = {"B169"}


def load(who):
    frames = []
    for sh in ("Set A", "Set B"):
        d = pd.read_excel(PKG / f"returned/Annotator_{who}.xlsx", sheet_name=sh, header=1, dtype=str)
        d = d[d.item_id.notna()].drop(columns=["context", "candidate_turn", "corpus"])
        for c in d.columns:
            if c != "item_id":
                d[c] = d[c].fillna("").str.strip().str.lower()
        if who == "A":
            d.loc[d.item_id.isin(EXCLUDE_A), [c for c in d.columns if c not in ("item_id", "notes")]] = ""
        frames.append(d)
    return pd.concat(frames).add_prefix(f"{who}_").rename(columns={f"{who}_item_id": "item_id"})


def boot(df, fn):
    rng = np.random.default_rng(SEED)
    idx = df.groupby("conv_id").indices
    ids = list(idx)
    vals = []
    for _ in range(B):
        d = df.iloc[np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])]
        try:
            v = fn(d)
            if v == v:
                vals.append(v)
        except ValueError:
            pass
    return [float(x) for x in np.percentile(vals, [2.5, 97.5])]


def kap(a, b, w=None):
    return cohen_kappa_score(a, b, weights=w) if len(set(a) | set(b)) > 1 else np.nan


def pabak(a, b):
    return 2 * float(np.mean(np.asarray(a) == np.asarray(b))) - 1


def main():
    key = pd.concat([pd.read_excel(PKG / "PRIVATE_answer_key.xlsx", sheet_name=s, dtype=str) for s in ("Set A", "Set B")])
    df = key.merge(load("A"), on="item_id").merge(load("B"), on="item_id")
    res, tables = {}, {}

    # ---------- Set A: ESConv seeker turns
    a = df[df.set == "A"].reset_index(drop=True)
    ok = a[(a.A_state != "") & (a.B_state != "")]
    res["setA_n"] = len(ok)
    res["setA_annotator_kappa"] = [kap(ok.A_state, ok.B_state)] + boot(ok, lambda d: kap(d.A_state, d.B_state))
    res["setA_annotator_agreement"] = float((ok.A_state == ok.B_state).mean())
    rows = []
    for lab in ("llm_vote", "claude", "gpt", "gemini"):
        for who in ("A", "B"):
            k = kap(ok[f"{who}_state"], ok[lab])
            rows.append(dict(labeler=lab, annotator=who, kappa=k, ci=boot(ok, lambda d: kap(d[f"{who}_state"], d[lab])),
                             macro_f1=f1_score(ok[f"{who}_state"], ok[lab], average="macro"),
                             agreement=float((ok[f"{who}_state"] == ok[lab]).mean())))
    tables["setA_llm_vs_annotator"] = pd.DataFrame(rows)
    res["setA_llm_vs_annotator"] = rows
    states = ["disclose", "accept", "resist", "neutral"]
    per = []
    for who in ("A", "B"):
        p, r, f, s = precision_recall_fscore_support(ok[f"{who}_state"], ok.llm_vote, labels=states, zero_division=0)
        per += [dict(annotator=who, state=st, human_n=int(n), precision=float(pp), recall=float(rr))
                for st, n, pp, rr in zip(states, s, p, r)]
    tables["setA_per_state"] = pd.DataFrame(per)
    res["setA_human_shares"] = {w: ok[f"{w}_state"].value_counts(normalize=True).round(3).to_dict() for w in "AB"}
    res["setA_vote_shares"] = ok.llm_vote.value_counts(normalize=True).round(3).to_dict()

    # ---------- AnnoMI expert anchors
    anc = df[(df.set == "B") & (df.corpus == "annomi") & (df.source == "human")]
    res["anchors"] = {w: dict(n=int((anc[f"{w}_state"] != "").sum()),
                              agreement=float((anc[f"{w}_state"] == anc.expert_label)[anc[f"{w}_state"] != ""].mean()))
                      for w in "AB"}

    # ---------- Set B
    bset = df[df.set == "B"].reset_index(drop=True)
    bset["condition"] = np.where(bset.source == "human", "human", bset.variant)
    rel = []
    for corpus, g in bset.groupby("corpus"):
        for field, w in (("state", None), ("relevance", "quadratic"), ("contradiction", None), ("sounds_like_ai", None)):
            gg = g[(g[f"A_{field}"] != "") & (g[f"B_{field}"] != "")]
            rel.append(dict(corpus=corpus, field=field, n=len(gg), agreement=float((gg[f"A_{field}"] == gg[f"B_{field}"]).mean()),
                            kappa=kap(gg[f"A_{field}"], gg[f"B_{field}"], w),
                            pabak=pabak(gg[f"A_{field}"], gg[f"B_{field}"]) if field in ("contradiction", "sounds_like_ai") else np.nan))
    tables["setB_reliability"] = pd.DataFrame(rel)
    res["setB_reliability"] = rel

    gen = bset[bset.source == "generated"]
    adh = []
    for (corpus, llm), g in gen[gen.variant == "M5"].groupby(["corpus", "generator"]):
        row = dict(corpus=corpus, generator=llm, n=len(g))
        for w in "AB":
            gg = g[g[f"{w}_state"] != ""]
            row[f"adherence_{w}"] = float((gg[f"{w}_state"] == gg.target_state).mean())
        adh.append(row)
    tables["setB_M5_adherence"] = pd.DataFrame(adh)
    pooled = {}
    for corpus, g in gen[gen.variant == "M5"].groupby("corpus"):
        pooled[corpus] = {w: float((g[f"{w}_state"] == g.target_state)[g[f"{w}_state"] != ""].mean()) for w in "AB"}
    res["setB_M5_adherence_pooled"] = pooled
    res["setB_vote_vs_annotator_generated"] = {w: kap(gen[gen[f"{w}_state"] != ""][f"{w}_state"],
                                                      gen[gen[f"{w}_state"] != ""].llm_vote) for w in "AB"}

    qual, mix = [], []
    for (corpus, cond), g in bset.groupby(["corpus", "condition"]):
        row = dict(corpus=corpus, condition=cond, n=len(g))
        for w in "AB":
            row[f"relevance_{w}"] = pd.to_numeric(g[f"{w}_relevance"], errors="coerce").mean()
            row[f"contradiction_{w}"] = float((g[f"{w}_contradiction"] == "yes").mean())
            row[f"ai_like_{w}"] = float((g[f"{w}_sounds_like_ai"] == "yes").mean())
            shares = g[g[f"{w}_state"] != ""][f"{w}_state"].value_counts(normalize=True)
            for st, v in shares.items():
                mix.append(dict(corpus=corpus, condition=cond, annotator=w, state=st, share=float(v)))
        qual.append(row)
    tables["setB_quality"] = pd.DataFrame(qual)
    tables["setB_state_mix"] = pd.DataFrame(mix)
    res["setB_quality"] = qual
    res["setB_state_mix"] = mix

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1, default=float)
    with pd.ExcelWriter(OUT / "tables.xlsx") as xw:
        for k, t in tables.items():
            t.to_excel(xw, sheet_name=k[:31], index=False)
    pd.set_option("display.width", 220)
    print(json.dumps({k: v for k, v in res.items() if k not in ("setB_state_mix", "setB_quality", "setA_llm_vs_annotator")},
                     indent=1, default=lambda x: round(float(x), 3)))
    for k in ("setA_llm_vs_annotator", "setA_per_state", "setB_M5_adherence", "setB_quality"):
        print(k); print(tables[k].round(3).to_string(index=False))
    m = tables["setB_state_mix"].pivot_table(index=["corpus", "condition"], columns=["annotator", "state"], values="share")
    print(m.round(2).to_string())


if __name__ == "__main__":
    main()
