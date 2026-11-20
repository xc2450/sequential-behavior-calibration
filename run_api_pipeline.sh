#!/bin/zsh
# API pipeline: Claude / GPT / Gemini as generators and as a majority-vote labeler/judge.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
# wait for earlier jobs (GPT/Gemini partial run, Claude human labeling, local ESConv generation)
while pgrep -f "run_api_partial.sh|api_annotate.py human|generate.py esconv (qwen3b|llama3b)" > /dev/null; do sleep 30; done
$PY src/api_llm.py claude gpt gemini                      # smoke test: keys + model IDs
$PY src/api_annotate.py human annomi                      # labeler validation vs AnnoMI human labels
$PY src/api_annotate.py human esconv                      # ESConv seeker states (all 15k turns)
$PY src/eval_stat.py esconv > logs/stat_esconv_api.log 2>&1
$PY src/eval_stat.py annomi > logs/stat_annomi.log 2>&1
for ds in annomi esconv; do
  for m in claude gpt gemini; do
    $PY src/generate.py $ds $m 100 2 > logs/gen_${ds}_${m}.log 2>&1
  done
  $PY src/api_annotate.py generated $ds
  $PY src/eval_llm.py $ds > logs/eval_llm_${ds}.log 2>&1
done
$PY -c "import sys; sys.path.insert(0,'src'); import api_llm, json; print(json.dumps(api_llm.usage_summary(), indent=1))"
echo API_PIPELINE_DONE
