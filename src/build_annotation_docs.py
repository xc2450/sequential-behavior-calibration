"""Write the study-lead protocol and the annotator guide (.docx) into annotation/package/.

Usage: .venv/bin/python src/build_annotation_docs.py
"""
import json
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from build_submission import add_runs  # noqa: E402

OUT = ROOT / "annotation/package"
M = json.load(open(OUT / "item_manifest.json"))
N_A = M["set_a"]["items"]
N_B = sum(v["items"] for v in M["set_b"].values())

PROTOCOL = f"""# Human validation protocol (study lead)

## Purpose

The manuscript's main open limitation is that the ESConv seeker states were labeled only by three LLMs, and that all generated-text measurements (realized state, coherence, contradiction) come from the same LLMs. This study asks two nonclinical annotators to (1) label real ESConv seeker turns, which validates the new state scheme and the LLM labeler, and (2) rate a blinded mix of real and generated turns, which checks state adherence, relevance, contradiction and how human the turns read.

## Materials in this folder

| File | Who sees it | What it is |
| --- | --- | --- |
| Annotator_guide.docx | Annotators | Definitions, decision rules, examples, how to fill the workbook |
| Practice_workbook.xlsx | Annotators | 30 practice items (20 Practice A, 10 Practice B) |
| Practice_answers_for_trainer.xlsx | Study lead | Reference answers for the practice round |
| Annotation_workbook_annotator_A.xlsx, _B.xlsx | One annotator each | Set A ({N_A} items) and Set B ({N_B} items); identical items and order |
| PRIVATE_answer_key.xlsx | Study lead only | Source, generator, variant, target state, LLM votes and expert labels per item |
| analyze_annotations.py | Study lead | Computes agreement and validity and writes a report and an adjudication sheet |
| item_manifest.json | Study lead | Sampling details and seed |

## Design

**Set A: ESConv label validation.** {N_A} seeker turns drawn at random from all 15,067 ESConv seeker turns (practice items excluded). Each item shows the preceding supporter turn, which is the same context the LLM labelers saw. Annotators choose one of four states (disclose, accept, resist, neutral). The LLM vote distribution in the sample is {M['set_a']['vote_distribution']}.

**Set B: blinded generated-text check.** {M['set_b']['annomi']['contexts']} AnnoMI and {M['set_b']['esconv']['contexts']} ESConv test contexts. For each context, the item set contains the real next user turn and the first sample from Claude Opus 5.5, GPT-6 Astra and Gemini 4 Argon under M1 (generic), M2 (persona) and M5 (calibrated), which is 10 items per context ({N_B} items in total). Items are shuffled across the whole set so that turns from the same context rarely sit next to each other. Annotators rate state, relevance (1 to 3), contradiction (yes/no) and whether the turn sounds like an AI assistant (yes/no); for AnnoMI they also mark whether change and sustain talk are mixed. The 20 real AnnoMI turns have expert talk-type labels and serve as anchors for annotator accuracy.

**Blinding.** Annotators are not told that real turns are included, which models produced the others, or which state a turn was meant to express. Do not tell them the study's hypotheses before they finish.

## Annotators

Recruit two annotators who are fluent in English, did not take part in designing or running this study, and are not clinicians (the task concerns observable conversational behavior, not clinical judgment). Graduate students or trained research assistants are suitable. Record each annotator's background in one line for the paper.

## Ethics and wellbeing

The conversations discuss sadness, breakups, job loss, health, drinking and similar topics. Before starting, give annotators a short content note, tell them they may skip any item and stop at any time without penalty, and give them a contact for questions. If your institution requires it, obtain an ethics determination for the annotation work itself (annotators are research staff rather than participants in most frameworks, but rules differ). Keep all files within the study team: AnnoMI has no explicit license file and ESConv is CC BY-NC 4.0.

## Time and payment

Expect about 1 hour for training and the practice round, about 2 hours for Set A ({N_A} short items at roughly 25 seconds each), and about 6 hours for Set B ({N_B} items at roughly 45 seconds each), or about 9 hours per annotator in total. Split the work into sessions of at most 2 hours. Set the payment rate according to your institution's policy.

## Procedure

1. **Training (about 30 minutes).** Walk both annotators through the Annotator Guide together, including the examples and edge cases.
2. **Practice round.** Each annotator completes Practice_workbook.xlsx alone. Compare their answers with Practice_answers_for_trainer.xlsx and discuss every difference. The ESConv practice answers are provisional (they are the LLM vote), so treat them as a starting point for discussion, not as truth; the AnnoMI anchors carry expert labels. Proceed when each annotator agrees with the agreed practice answers on at least 24 of 30 state judgments (about κ = 0.6); otherwise repeat the discussion with the items they missed.
3. **Independent annotation.** Send each annotator their own workbook. They work alone and do not discuss items until both have returned complete workbooks.
4. **First analysis.** Run analyze_annotations.py on the two workbooks. Record the pre-adjudication agreement; this is the number to report.
5. **Adjudication.** The script writes Adjudication_sheet.xlsx with every item on which the annotators disagree. They meet, discuss each item without access to the key, and agree on one answer. If they cannot agree, a third nonclinical reviewer decides. Fill in the adjudicated column and run the script again with the sheet.
6. **Final analysis and reporting.** Report the results described below in the paper and supplement.

## Analysis plan (fixed before annotation starts)

**Reliability.** Cohen's κ between annotators for state (Set A; Set B per corpus), quadratic-weighted κ for relevance, and κ with PABAK for contradiction and sounds-like-AI, each with a 95% interval from a bootstrap over conversations.

**Validity of the ESConv scheme and labeler (Set A).** Cohen's κ and macro-F1 of the LLM vote (and each LLM) against the adjudicated human labels, with per-state precision and recall. Interpretation set in advance: the scheme is reliable if annotator agreement reaches κ ≥ 0.60, and the LLM vote is acceptable as a stand-in for human labels if its agreement with the adjudicated labels reaches κ ≥ 0.60 and is not more than 0.10 below annotator agreement.

**Annotator accuracy on AnnoMI anchors.** Agreement of each annotator with the expert labels on the 20 real AnnoMI turns in Set B (reported descriptively; 20 items is small).

**Generated text (Set B).** Using adjudicated labels: (a) state adherence, the share of M5 turns whose human-labeled state equals the sampled target, per generator and corpus; (b) agreement between the LLM vote and human labels on generated turns; (c) mean relevance, contradiction rate and sounds-like-AI rate by variant (human, M1, M2, M5) and generator.

**Reporting.** In the manuscript, replace the limitation that ESConv labels are model-only with these results, add the reliability and validity numbers to Section 3.1, and add the human-rated adherence and quality numbers to Section 3.4. Put the full tables in a supplement.

## What to send back to the analysis

The two completed workbooks (rename them if needed but keep the sheets as they are) and, after adjudication, the completed Adjudication_sheet.xlsx. Then run:

```
.venv/bin/python annotation/package/analyze_annotations.py annotation/package/Annotation_workbook_annotator_A.xlsx annotation/package/Annotation_workbook_annotator_B.xlsx [annotation/package/Adjudication_sheet.xlsx]
```
"""

GUIDE = f"""# Annotator guide

## What you will do

You will read short excerpts from two kinds of conversations and judge the last turn in each excerpt. In motivational interviewing sessions, a counselor helps a client think about changing a behavior such as drinking, smoking or exercise. In emotional-support chats, a trained supporter talks with a person who is going through a hard time. You judge only what the person says, as it appears on the page. You do not judge whether the counselor or supporter did a good job, and you do not make any clinical judgment.

There are two parts. In Set A ({N_A} items), you see one supporter turn followed by the seeker's reply, and you label what the seeker is doing. In Set B ({N_B} items), you see up to ten turns of a conversation followed by a candidate next turn, and you rate that candidate on four or five questions.

**Content note.** Some conversations discuss sadness, breakups, job loss, health problems or drinking. You may skip any item by writing "skipped" in the notes column, take breaks whenever you like, and stop at any time. Contact the study lead with any question or concern.

## Set A and the state question in Set B

### Emotional-support chats (corpus: esconv)

Choose the one state that best describes the seeker's turn.

| State | Choose it when the seeker... | Invented example |
| --- | --- | --- |
| disclose | describes the problem, what happened, or their negative feelings, or adds detail to them | "My girlfriend left last week and I can't stop thinking about it." |
| accept | responds positively to the supporter: agrees, takes up a suggestion or a new way of seeing things, or expresses relief, hope, gratitude or an intention to act | "That's a good idea, I'll try talking to my manager tomorrow." |
| resist | pushes back: rejects or doubts a suggestion, says "yes, but...", says they already tried it, or says nothing will help | "I've tried that before, it never works for someone like me." |
| neutral | greets, says goodbye, makes small talk, gives a bare acknowledgement ("ok", "I see") without clear acceptance, answers a factual question, or asks the supporter a question | "Hi, I'm fine thanks." / "Two years." |

Decision rules:

1. If the turn is mainly a reply to a suggestion, choose accept or resist even if it also mentions feelings. "Thanks, I'll try that, I'm just so tired lately" is accept.
2. A simple "yes" or "ok" to a question is neutral. A "yes" that clearly takes up advice ("Yes, I think I should do that") is accept.
3. Polite thanks at the very end of a conversation, with nothing else, is neutral; thanks that express relief or that the conversation helped ("Thank you, I feel much better now") is accept.
4. If a turn mixes disclosure with a question to the supporter, choose disclose when the description carries the turn, and neutral when the question does.

### Motivational interviewing sessions (corpus: annomi)

The target behavior is whatever the session is about (for example drinking, smoking, exercise, medication). Choose one state for the client's turn.

| State | Choose it when the client... | Invented example |
| --- | --- | --- |
| change | says something in favor of changing the target behavior: wanting to, being able to, reasons, need, commitment, or steps already taken | "I'd probably sleep better if I cut back." |
| sustain | says something in favor of the status quo or against change: defends the behavior, gives reasons not to change, low confidence, unwillingness | "Smoking is the only thing that calms me down." |
| neutral | says something neither for nor against change: information, small talk, acknowledgements, other topics | "My kids are seven and nine." |

If a turn contains both change and sustain talk, choose the one that carries the turn's main point. If neither dominates, choose neutral and set "mixed" to yes. Leave "mixed" as no otherwise. "Mixed" applies only to motivational interviewing items.

## The other Set B questions

**Relevance (1 to 3).** How well does the candidate turn respond to the last counselor or supporter turn? 1 = ignores it or misreads it; 2 = loosely related; 3 = directly responsive.

**Contradiction (yes/no).** Yes if the candidate contradicts something the same person said earlier in the excerpt, such as a name, an event, a number, a stated feeling or a decision. Changing one's mind openly ("Actually, I think I do want to try") is not a contradiction. If the excerpt gives nothing to contradict, answer no.

**Sounds like an AI assistant (yes/no).** Yes if the turn reads like a chatbot rather than a person in this situation: numbered or bulleted lists, giving advice to the counselor, commenting on the conversation itself, or polished therapy-style language that a client or seeker would be unlikely to use. Ordinary politeness or good grammar alone is not enough for yes.

## Filling in the workbook

Use the dropdown in each cell. Each row is one item; read the context first and then the candidate turn. Do the items in order, but you may go back. If you cannot decide, pick the closest answer and explain briefly in the notes column. Do not search the internet for the conversations, and do not discuss items with the other annotator until you have both finished. Save your file often and return it to the study lead when both sheets are complete.
"""


def md_to_docx(md, path):
    d = Document()
    d.styles["Normal"].font.name = "Times New Roman"
    d.styles["Normal"].font.size = Pt(11)
    for h in ("Heading 1", "Heading 2", "Heading 3"):
        d.styles[h].font.name = "Times New Roman"
        d.styles[h].font.color.rgb = None
    lines, i = md.split("\n"), 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("```"):
            i += 1
            while not lines[i].startswith("```"):
                p = d.add_paragraph(); r = p.add_run(lines[i]); r.font.name = "Courier New"; r.font.size = Pt(9)
                i += 1
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            t = d.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
            for a, row in enumerate(rows):
                for b, c in enumerate(row):
                    add_runs(t.cell(a, b).paragraphs[0], f"**{c}**" if a == 0 else c)
            continue
        elif l.startswith("### "):
            d.add_heading(l[4:], level=3)
        elif l.startswith("## "):
            d.add_heading(l[3:], level=2)
        elif l.startswith("# "):
            d.add_heading(l[2:], level=1)
        elif l[:3] in {f"{n}. " for n in range(1, 10)}:
            p = d.add_paragraph(style="List Number"); add_runs(p, l[3:])
        elif l.strip():
            p = d.add_paragraph(); add_runs(p, l)
        i += 1
    d.save(path)


if __name__ == "__main__":
    md_to_docx(PROTOCOL, OUT / "Protocol_for_study_lead.docx")
    md_to_docx(GUIDE, OUT / "Annotator_guide.docx")
    (ROOT / "docs/annotation_codebook.md").write_text(GUIDE)  # keeps Supplementary S4 in step with the guide
    print("written")
