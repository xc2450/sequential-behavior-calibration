"""Score the human validation study.

Usage:
  python analyze_annotations.py WORKBOOK_A.xlsx WORKBOOK_B.xlsx [ADJUDICATION_SHEET.xlsx]

Without an adjudication sheet: reports pre-adjudication agreement and writes Adjudication_sheet.xlsx
listing every disagreement. With it: also uses the adjudicated answers ("final" labels) to report
validity of the LLM labels, annotator accuracy on AnnoMI expert anchors, and human ratings of the
generated text. Needs PRIVATE_answer_key.xlsx in the same folder as this script.
Writes annotation_report.md and annotation_results.xlsx next to this script.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
FIELDS = {"Set A": ["state"], "Set B": ["state", "mixed", "relevance", "contradiction", "sounds_like_ai"]}
B_BOOT, SEED = 1000, 7


def read_workbook(path, who):
    out = []
    for sh, fields in FIELDS.items():
        d = pd.read_excel(path, sheet_name=sh, header=1, dtype=str)
        d = d[d.item_id.notna()]
        for f in fields:
            out.append(d[["item_id", f]].rename(columns={f: "value"}).assign(field=f, annotator=who))
    r = pd.concat(out)
    r["value"] = r.value.fillna("").str.strip().str.lower()
    return r


def kappa(a, b, weights=None):
    a, b = np.asarray(a), np.asarray(b)
    if len(set(a) | set(b)) < 2:
        return np.nan
    return cohen_kappa_score(a, b, weights=weights)


def pabak(a, b, k=2):
    po = float(np.mean(np.asarray(a) == np.asarray(b)))
    return (k * po - 1) / (k - 1)


def boot_ci(df, fn, groups="conv_id"):
    rng = np.random.default_rng(SEED)
    ids = df[groups].unique()
    idx = df.groupby(groups).indices
    vals = []
    for _ in range(B_BOOT):
        pick = rng.choice(ids, len(ids), replace=True)
        d = df.iloc[np.concatenate([idx[i] for i in pick])]
        try:
            vals.append(fn(d))
        except ValueError:
            pass
    vals = np.array([v for v in vals if v == v])
    return (np.nan, np.nan) if len(vals) < 50 else tuple(np.percentile(vals, [2.5, 97.5]))


def fmt(x, ci=None):
    s = "n/a" if x != x else f"{x:.2f}"
    return s if ci is None or ci[0] != ci[0] else f"{s} [{ci[0]:.2f}, {ci[1]:.2f}]"


def main(path_a, path_b, path_adj=None):
    key = pd.concat([pd.read_excel(HERE / "PRIVATE_answer_key.xlsx", sheet_name=s, dtype=str) for s in ("Set A", "Set B")])
    long = pd.concat([read_workbook(path_a, "A"), read_workbook(path_b, "B")])
    wide = long.pivot_table(index=["item_id", "field"], columns="annotator", values="value", aggfunc="first").reset_index()
    wide = wide.merge(key, on="item_id")
    wide = wide[~((wide.field == "mixed") & (wide.corpus != "annomi"))]
    wide["done"] = (wide.A != "") & (wide.B != "") & (wide.A != "skipped") & (wide.B != "skipped")
    done = wide.done
    rep, tables = ["# Human validation results", ""], {}
    rep.append(f"Items with both answers: {int(done.sum())} of {len(wide)} item-field pairs "
               f"({int((~done).sum())} blank or skipped excluded).")

    # ---------------- reliability
    rep += ["", "## Inter-annotator reliability (pre-adjudication)", "",
            "| Set | Corpus | Field | n | Raw agreement | Cohen's κ [95% CI] | PABAK |", "| --- | --- | --- | --- | --- | --- | --- |"]
    rel = []
    for (s, corpus, field), g in wide[done].groupby(["set", "corpus", "field"]):
        w = "quadratic" if field == "relevance" else None
        k = kappa(g.A, g.B, w)
        ci = boot_ci(g.reset_index(drop=True), lambda d: kappa(d.A, d.B, w))
        pb = pabak(g.A, g.B) if field in ("contradiction", "sounds_like_ai", "mixed") else np.nan
        rel.append(dict(set=s, corpus=corpus, field=field, n=len(g), agreement=float((g.A == g.B).mean()), kappa=k,
                        lo=ci[0], hi=ci[1], pabak=pb))
        rep.append(f"| {s} | {corpus} | {field}{' (weighted)' if w else ''} | {len(g)} | {(g.A == g.B).mean():.0%} | "
                   f"{fmt(k, ci)} | {fmt(pb)} |")
    tables["reliability"] = pd.DataFrame(rel)

    # ---------------- adjudication
    dis = wide[done & (wide.A != wide.B)]
    if path_adj is None:
        adj = dis[["item_id", "set", "corpus", "field", "A", "B"]].rename(columns={"A": "annotator_A", "B": "annotator_B"})
        adj["adjudicated"] = ""
        sheets = {"Set A": "Set A", "Set B": "Set B"}
        items = pd.concat([pd.read_excel(path_a, sheet_name=s, header=1, dtype=str)[["item_id", "context", "candidate_turn"]]
                           for s in sheets])
        adj = adj.merge(items, on="item_id", how="left")[["item_id", "set", "corpus", "field", "context", "candidate_turn",
                                                           "annotator_A", "annotator_B", "adjudicated"]]
        adj.to_excel(HERE / "Adjudication_sheet.xlsx", index=False)
        rep += ["", f"Adjudication_sheet.xlsx lists {len(adj)} disagreements. Fill the 'adjudicated' column and rerun "
                    "with the sheet to get the validity results."]
        final = wide[done & (wide.A == wide.B)].assign(final=lambda d: d.A)
        rep += ["", "*Until adjudication, the results below use only items on which the annotators agreed.*"]
    else:
        adj = pd.read_excel(path_adj, dtype=str)
        adj["adjudicated"] = adj.adjudicated.fillna("").str.strip().str.lower()
        m = wide.merge(adj[["item_id", "field", "adjudicated"]], on=["item_id", "field"], how="left")
        m["final"] = np.where(m.A == m.B, m.A, m.adjudicated.fillna(""))
        final = m[m.done & (m.final != "")]
        rep += ["", f"Final labels: annotator agreement plus {int((adj.adjudicated != '').sum())} adjudicated items."]

    st = final[final.field == "state"]

    # ---------------- Set A validity of the LLM labels
    a = st[st.set == "A"]
    if len(a):
        rep += ["", "## Set A: LLM labels against human labels (ESConv seeker turns)", "",
                "| Labeler | n | Cohen's κ [95% CI] | Macro-F1 |", "| --- | --- | --- | --- |"]
        va = []
        for lab in ("llm_vote", "claude", "gpt", "gemini"):
            k = kappa(a.final, a[lab]); ci = boot_ci(a.reset_index(drop=True), lambda d: kappa(d.final, d[lab]))
            f1 = f1_score(a.final, a[lab], average="macro")
            va.append(dict(labeler=lab, n=len(a), kappa=k, lo=ci[0], hi=ci[1], macro_f1=f1))
            rep.append(f"| {lab} | {len(a)} | {fmt(k, ci)} | {f1:.2f} |")
        tables["setA_validity"] = pd.DataFrame(va)
        labels = ["disclose", "accept", "resist", "neutral"]
        p, r, f, s = precision_recall_fscore_support(a.final, a.llm_vote, labels=labels, zero_division=0)
        rep += ["", "Per state, LLM vote vs human:", "", "| State | Human count | Precision | Recall |", "| --- | --- | --- | --- |"]
        rep += [f"| {lab} | {int(n)} | {pp:.2f} | {rr:.2f} |" for lab, n, pp, rr in zip(labels, s, p, r)]
        tables["setA_confusion"] = pd.crosstab(a.final.rename("human"), a.llm_vote.rename("llm_vote"))

    # ---------------- AnnoMI anchors
    anch = wide[(wide.field == "state") & (wide.corpus == "annomi") & (wide.source == "human") & wide.expert_label.notna()]
    if len(anch):
        rep += ["", "## Annotator accuracy on AnnoMI expert anchors (real client turns in Set B)", ""]
        for who in ("A", "B"):
            g = anch[(anch[who] != "") & (anch[who] != "skipped")]
            rep.append(f"- Annotator {who}: {(g[who] == g.expert_label).mean():.0%} agreement with experts "
                       f"(κ = {fmt(kappa(g[who], g.expert_label))}, n = {len(g)}).")

    # ---------------- Set B generated text
    b = final[final.set == "B"]
    if len(b):
        bs = b[(b.field == "state") & (b.source == "generated")]
        rep += ["", "## Set B: human ratings of generated and real turns", "",
                "State adherence (human-labeled state equals the sampled target), M5 turns:", "",
                "| Corpus | Generator | n | Adherence |", "| --- | --- | --- | --- |"]
        ad = []
        for (corpus, gen), g in bs[bs.variant == "M5"].groupby(["corpus", "generator"]):
            ad.append(dict(corpus=corpus, generator=gen, n=len(g), adherence=float((g.final == g.target_state).mean())))
            rep.append(f"| {corpus} | {gen} | {len(g)} | {(g.final == g.target_state).mean():.0%} |")
        tables["setB_adherence"] = pd.DataFrame(ad)
        if len(bs):
            rep += ["", f"LLM vote vs human state on generated turns: κ = {fmt(kappa(bs.final, bs.llm_vote))} "
                        f"(n = {len(bs)})."]
        cond = b.assign(condition=np.where(b.source == "human", "human", b.variant))
        q = []
        for (corpus, c), g in cond.groupby(["corpus", "condition"]):
            rel_ = pd.to_numeric(g[g.field == "relevance"].final, errors="coerce")
            con = g[g.field == "contradiction"].final
            ai = g[g.field == "sounds_like_ai"].final
            q.append(dict(corpus=corpus, condition=c, relevance=rel_.mean(), contradiction=(con == "yes").mean(),
                          sounds_like_ai=(ai == "yes").mean(), n=int((g.field == "relevance").sum())))
        qd = pd.DataFrame(q); tables["setB_quality"] = qd
        rep += ["", "Quality by condition (human = real next turn):", "",
                "| Corpus | Condition | n | Mean relevance (1-3) | Contradiction | Sounds like AI |", "| --- | --- | --- | --- | --- | --- |"]
        rep += [f"| {r.corpus} | {r.condition} | {r.n} | {r.relevance:.2f} | {r.contradiction:.0%} | {r.sounds_like_ai:.0%} |"
                for r in qd.itertuples()]

    (HERE / "annotation_report.md").write_text("\n".join(rep) + "\n")
    with pd.ExcelWriter(HERE / "annotation_results.xlsx") as xw:
        for name, t in tables.items():
            t.to_excel(xw, sheet_name=name[:31], index=name.endswith("confusion"))
    print("\n".join(rep))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
