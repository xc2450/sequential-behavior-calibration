# Sequential behavioral calibration for LLM user simulators

Code, prompts, aggregate results and human-annotation labels for the manuscript *Beyond Persona Prompting: Sequential Behavioral Calibration for LLM User Simulators* (Xi (Leslie) Chen, Columbia University; manuscript under review at Frontiers in Digital Health).

The method separates a simulated user's next turn into two decisions. A small statistical model, fit on human conversations, chooses the user's next behavioral state from the previous state and the counselor's preceding strategy; an LLM then writes a turn that expresses that state. The repository compares this conditional calibration (M5) with generic prompting (M1), persona prompting (M2), global-frequency sampling (M3) and first-order Markov sampling (M4) on two corpora, AnnoMI (motivational interviewing) and ESConv (emotional support).

## Repository layout

| Path | Contents |
| --- | --- |
| `src/prepare.py` | Builds turn tables and fixes conversation-level 60/20/20 splits |
| `src/codebooks.py` | State definitions: AnnoMI change/sustain/neutral; ESConv disclose/accept/resist/neutral |
| `src/statmodels.py` | State models M3 (global), M4 (Markov), M5 (multinomial logistic regression) |
| `src/metrics.py` | Conditional divergence D, noise floor, conversation-clustered bootstrap |
| `src/eval_stat.py`, `src/cv_annomi.py` | State-model evaluation on the test split and 5-fold cross-validation |
| `src/api_llm.py`, `src/api_annotate.py` | Claude / GPT / Gemini interface with a response cache; three-model labeling and judging |
| `src/generate.py`, `src/eval_llm.py` | Simulated-turn generation (M1-M5) and evaluation of generated text |
| `src/llm.py`, `src/label_human.py`, `src/text_classifier.py` | Local open-weight models (MLX) and earlier labeling baselines |
| `src/build_annotation_package.py`, `src/build_annotation_docs.py`, `src/human_validation.py` | Human-validation item sets, annotator documents and analysis |
| `src/order_effects.py`, `src/markov_gap.py` | Robustness checks added in revision: order effects in generation, labeling and judging; how large a difference between the Markov and conditional models the design could detect |
| `src/revision_checks.py` | Further checks added in revision (results in `results/revision_checks/`): which inputs of the conditional state model matter, agreement of the labeler with the human annotators by variant, generator and state, divergence without the labeler from the generator's own family, paired coherence and persona differences, and ESConv without the pilot contexts |
| `config/models.json` | Model identifiers for the API generators and labelers |
| `results/` | Aggregate results (CSV/JSON/XLSX) behind every number in the manuscript |
| `results/run_logs/api_calls.csv` | Log of every API call: SHA-256 fingerprint of the request, model, completion status and token counts (no request or reply text) |
| `annotation/release/human_annotations_labels_only.csv` | Both annotators' labels per item, with item metadata and LLM labels (no conversation text) |
| `annotation/package/` | Annotator guide, study-lead protocol, item manifest and the agreement-analysis script |
| `paper/make_figures.py`, `paper/make_figure1.py`, `paper/figures/` | Figure scripts and 300-dpi figures |
| `run_pipeline.sh`, `run_api_pipeline.sh`, `run_esconv_n500.sh` | End-to-end pipelines |

## Data

The corpora are not redistributed here. Download them into `data/raw/`:

```
git clone https://github.com/uccollab/AnnoMI data/raw/AnnoMI
git clone https://github.com/thu-coai/Emotional-Support-Conversation data/raw/Emotional-Support-Conversation
```

ESConv is released under CC BY-NC 4.0; check AnnoMI's terms before reuse. Generated turns and model labels are derived from these corpora and are available from the author on request.

## Reproducing the results

1. `python3 -m venv --system-site-packages .venv && .venv/bin/pip install mlx-lm anthropic openai google-genai sentence-transformers scikit-learn pandas openpyxl python-docx statsmodels`
2. Put API keys in a `.env` file in the project root (`STUDY_ANTHROPIC_API_KEY`, `STUDY_OPENAI_API_KEY`, `STUDY_GOOGLE_API_KEY`). The file is ignored by git.
3. `.venv/bin/python src/prepare.py`, then `./run_api_pipeline.sh` (labeling, state models, generation, evaluation), `./run_esconv_n500.sh` (500-context ESConv evaluation) and `.venv/bin/python src/cv_annomi.py`.
4. `src/human_validation.py` computes the human-validation results from the annotators' returned workbooks, which are not released because they contain corpus text. `annotation/release/human_annotations_labels_only.csv` holds the same labels for every item, so the agreement statistics can be recomputed from it directly.

Hosted models change over time, so regenerated text will differ in detail from the published run. The local MLX models need Apple Silicon.

## License

Code: MIT (see `LICENSE`). Data derived from AnnoMI and ESConv remain subject to those datasets' terms.

## Citation

Chen X. Beyond persona prompting: sequential behavioral calibration for LLM user simulators. Manuscript under review, Frontiers in Digital Health (2026).
