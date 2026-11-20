#!/bin/zsh
# Scaled ESConv LLM-stage evaluation: 500 test contexts (first 100 = pilot), API generators only.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
for m in claude gpt gemini; do
  $PY src/generate.py esconv $m 500 2 > logs/gen_esconv_${m}_n500.log 2>&1 &
done
wait   # the three providers run in parallel
$PY src/api_annotate.py generated esconv 500 claude,gpt,gemini
$PY src/eval_llm.py esconv 500 claude,gpt,gemini > logs/eval_llm_esconv_n500.log 2>&1
$PY -c "import sys; sys.path.insert(0,'src'); import api_llm, json; print(json.dumps(api_llm.usage_summary(), indent=1))"
echo N500_DONE
