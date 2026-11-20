"""Build the human-validation package for two nonclinical annotators.

Set A  ESConv label validation: 300 random seeker turns (any split), each with the preceding supporter
       turn (what the LLM labelers saw). Annotators assign the seeker state.
Set B  Blinded generated-text check: AnnoMI 20 contexts and ESConv 30 contexts; per context the real next
       turn plus sample 0 from Claude/GPT/Gemini under M1, M2 and M5 (10 items), shuffled across the set.
       Fields: state, mixed (AnnoMI), relevance 1-3, contradiction Y/N, sounds-like-AI Y/N.
Practice  30 items from validation conversations, never in Sets A/B.

Writes annotation/package/: annotator workbooks (A and B, identical items), practice workbook and
practice answers, PRIVATE answer key, and the item manifest. Usage: .venv/bin/python src/build_annotation_package.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).parent))
from eval_stat import load_turns
from generate import history_text, select_contexts
from statmodels import build_prefixes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "annotation/package"
SEED = 20261119
N_A, N_CTX = 300, {"annomi": 20, "esconv": 30}
GENS, VARIANTS = ("claude", "gpt", "gemini"), ("M1", "M2", "M5")
STATES = {"annomi": ["change", "sustain", "neutral"], "esconv": ["disclose", "accept", "resist", "neutral"]}
ROLE = {"annomi": ("Counselor", "Client"), "esconv": ("Supporter", "Seeker")}


def clip(s, n=600):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "..."


def set_a(rng):
    t = pd.read_parquet(ROOT / "data/processed/esconv_turns.parquet")
    lab = pd.read_parquet(ROOT / "data/labels/esconv_user_states.parquet")
    P = build_prefixes(t.merge(lab[["conv_id", "turn_idx", "label"]], on=["conv_id", "turn_idx"])
                       .assign(state=lambda d: d.label.where(d.role == "user")))
    P = P.merge(lab, on=["conv_id", "turn_idx"])
    practice = P[P.split == "val"].sample(10, random_state=SEED)
    pool = P.drop(practice.index)
    items = pool.sample(N_A, random_state=SEED + 1)
    def rows(df):
        return [dict(corpus="esconv", set="A", conv_id=r.conv_id, turn_idx=int(r.turn_idx),
                     context=f"Supporter: {clip(r.last_couns) or '(conversation start)'}", candidate=clip(r.text),
                     source="human", generator="", variant="", target_state="", llm_vote=r.label,
                     claude=r.claude, gpt=r.gpt, gemini=r.gemini, expert_label="") for r in df.itertuples()]
    return rows(items), rows(practice)


def set_b(ds, rng):
    turns = load_turns(ds)
    P = build_prefixes(turns)
    n = 100 if ds == "annomi" else 500
    ctx = select_contexts(P, n).reset_index(drop=True)
    gen = pd.concat([pd.read_json(ROOT / f"data/generated/{ds}_{g}.jsonl", lines=True) for g in GENS])
    gen = gen[(gen["sample"] == 0) & gen.model.isin(VARIANTS)]
    ann = pd.read_parquet(ROOT / "data/generated" /
                          ("annomi_annotations_api.parquet" if ds == "annomi" else "esconv_annotations_api_n500.parquet"))
    vote = {(r.conv_id, r.turn_idx, r.llm, r.model, r.sample): r.realized for r in ann.itertuples()}
    order = rng.permutation(len(ctx))
    chosen, practice = ctx.iloc[order[:N_CTX[ds]]], ctx.iloc[order[N_CTX[ds]:N_CTX[ds] + 5]]

    def rows(df):
        out = []
        for c in df.itertuples():
            prefix = history_text(turns, ds, c.conv_id, c.turn_idx)
            out.append(dict(corpus=ds, set="B", conv_id=c.conv_id, turn_idx=int(c.turn_idx), context=prefix,
                            candidate=clip(c.text), source="human", generator="", variant="", target_state="",
                            llm_vote=vote.get((c.conv_id, c.turn_idx, "human", "H", 0), ""),
                            expert_label=c.y if ds == "annomi" else ""))
            g = gen[(gen.conv_id == c.conv_id) & (gen.turn_idx == c.turn_idx)]
            for r in g.itertuples():
                out.append(dict(corpus=ds, set="B", conv_id=c.conv_id, turn_idx=int(c.turn_idx), context=prefix,
                                candidate=clip(r.text), source="generated", generator=r.llm, variant=r.model,
                                target_state=r.target_state or "",
                                llm_vote=vote.get((c.conv_id, c.turn_idx, r.llm, r.model, 0), ""), expert_label=""))
        return out
    return rows(chosen), rows(practice)


# ------------------------------------------------------------------ workbooks
HEAD = Font(bold=True, color="FFFFFF")
FILL = PatternFill("solid", fgColor="2A78D6")
WRAP = Alignment(wrap_text=True, vertical="top")


def sheet(wb, title, df, fields, note):
    ws = wb.create_sheet(title)
    ws.append([note]); ws["A1"].font = Font(italic=True)
    cols = ["item_id", "corpus", "context", "candidate_turn"] + [f for f, _ in fields] + ["notes"]
    ws.append(cols)
    for c in ws[2]:
        c.font, c.fill = HEAD, FILL
    for r in df.itertuples():
        ws.append([r.item_id, r.corpus, r.context, r.candidate] + [""] * (len(fields) + 1))
    widths = {"item_id": 10, "corpus": 9, "context": 70, "candidate_turn": 50, "notes": 30}
    for i, name in enumerate(cols, 1):
        letter = ws.cell(row=2, column=i).column_letter
        ws.column_dimensions[letter].width = widths.get(name, 14)
        for row in ws.iter_rows(min_row=3, min_col=i, max_col=i):
            row[0].alignment = WRAP
    last = ws.max_row
    for j, (name, opts) in enumerate(fields):
        col = ws.cell(row=2, column=5 + j).column_letter
        for corpus, choices in (opts.items() if isinstance(opts, dict) else [(None, opts)]):
            dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Invalid", error="Pick a value from the list.")
            ws.add_data_validation(dv)
            for rr in range(3, last + 1):
                if corpus is None or ws.cell(row=rr, column=2).value == corpus:
                    dv.add(f"{col}{rr}")
    ws.freeze_panes = "C3"
    return ws


def workbook(path, a, b, who):
    wb = Workbook()
    ws = wb.active; ws.title = "Start here"
    for line in (f"Annotator: {who}", "",
                 "Read the Annotator Guide before you start. Work alone; do not discuss items with the other annotator.",
                 "Set A: label the seeker's turn (one field). Set B: rate each candidate next turn (four or five fields).",
                 "Use the dropdowns. Leave a field blank only if you truly cannot decide, and say why in 'notes'.",
                 "Some conversations discuss sadness, loss, relationships, health or substance use. You may skip any item "
                 "(write 'skipped' in notes) and take breaks whenever you like.",
                 "Save often. Return this file to the study lead when both sheets are complete."):
        ws.append([line])
    ws.column_dimensions["A"].width = 120
    if a is not None:
        sheet(wb, "Set A", a, [("state", {"esconv": STATES["esconv"]})],
              "Set A: what is the SEEKER doing in this turn? Use the ESConv states in the guide.")
    if b is not None:
        sheet(wb, "Set B", b, [("state", STATES), ("mixed", {"annomi": ["yes", "no"]}), ("relevance", ["1", "2", "3"]),
                               ("contradiction", ["yes", "no"]), ("sounds_like_ai", ["yes", "no"])],
              "Set B: rate the candidate next turn (last line) given the conversation so far. Use the state list for the item's corpus.")
    wb.save(path)


def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    a_items, a_practice = set_a(rng)
    b_items, b_practice = [], []
    for ds in ("annomi", "esconv"):
        it, pr = set_b(ds, rng)
        b_items += it; b_practice += pr
    # AnnoMI practice anchors: validation-split client turns with expert labels
    t = pd.read_parquet(ROOT / "data/processed/annomi_turns.parquet")
    P = build_prefixes(t)
    anc = P[P.split == "val"].sample(10, random_state=SEED + 2)
    anchors = [dict(corpus="annomi", set="A", conv_id=r.conv_id, turn_idx=int(r.turn_idx),
                    context=f"Counselor: {clip(r.last_couns) or '(conversation start)'}", candidate=clip(r.text),
                    source="human", generator="", variant="", target_state="", llm_vote="", expert_label=r.y)
               for r in anc.itertuples()]

    A = pd.DataFrame(a_items).sample(frac=1, random_state=SEED + 3).reset_index(drop=True)
    B = pd.DataFrame(b_items).sample(frac=1, random_state=SEED + 4).reset_index(drop=True)
    A["item_id"] = [f"A{i + 1:03d}" for i in range(len(A))]
    B["item_id"] = [f"B{i + 1:03d}" for i in range(len(B))]
    pa = pd.DataFrame(a_practice + anchors).sample(frac=1, random_state=SEED + 5).reset_index(drop=True)
    pb = pd.DataFrame(b_practice).sample(n=10, random_state=SEED + 6).reset_index(drop=True)
    pa["item_id"] = [f"PA{i + 1:02d}" for i in range(len(pa))]
    pb["item_id"] = [f"PB{i + 1:02d}" for i in range(len(pb))]

    for who in ("A", "B"):
        workbook(OUT / f"Annotation_workbook_annotator_{who}.xlsx", A, B, f"Annotator {who}")
    # practice: Set A practice holds both ESConv seeker turns and AnnoMI client anchors (state lists differ)
    wb_path = OUT / "Practice_workbook.xlsx"
    pa_sheet = pa.copy()
    wb = Workbook(); ws = wb.active; ws.title = "Start here"
    ws.append(["Practice round: 30 items. Complete them alone, then go through the answers with the study lead."])
    ws.column_dimensions["A"].width = 120
    sheet(wb, "Practice A", pa_sheet, [("state", STATES)], "Practice A: label the user's turn (client or seeker).")
    sheet(wb, "Practice B", pb, [("state", STATES), ("mixed", {"annomi": ["yes", "no"]}), ("relevance", ["1", "2", "3"]),
                                 ("contradiction", ["yes", "no"]), ("sounds_like_ai", ["yes", "no"])],
          "Practice B: rate the candidate next turn given the conversation so far.")
    wb.save(wb_path)

    key_cols = ["item_id", "set", "corpus", "conv_id", "turn_idx", "source", "generator", "variant", "target_state",
                "llm_vote", "claude", "gpt", "gemini", "expert_label"]
    with pd.ExcelWriter(OUT / "PRIVATE_answer_key.xlsx") as xw:
        pd.DataFrame([["Do not share this file with annotators. It identifies each item's source and the "
                       "automatic and expert labels used to score the annotations."]]).to_excel(
            xw, sheet_name="README", index=False, header=False)
        A.reindex(columns=key_cols).to_excel(xw, sheet_name="Set A", index=False)
        B.reindex(columns=key_cols).to_excel(xw, sheet_name="Set B", index=False)
        pa.reindex(columns=key_cols).to_excel(xw, sheet_name="Practice A", index=False)
        pb.reindex(columns=key_cols).to_excel(xw, sheet_name="Practice B", index=False)

    manifest = dict(created="2026-11-19", seed=SEED,
                    set_a=dict(items=len(A), corpus="esconv", sampling="simple random over all 15,067 seeker turns "
                               "minus practice items", vote_distribution=A.llm_vote.value_counts().to_dict()),
                    set_b={ds: dict(contexts=N_CTX[ds], items=int((B.corpus == ds).sum()),
                                    by_source=B[B.corpus == ds].assign(k=lambda d: d.source + ":" + d.generator + ":" + d.variant)
                                    .k.value_counts().to_dict()) for ds in N_CTX},
                    practice=dict(practice_a=len(pa), practice_b=len(pb)))
    json.dump(manifest, open(OUT / "item_manifest.json", "w"), indent=1)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
