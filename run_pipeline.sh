#!/bin/zsh
# Sequential GPU pipeline (one MLX model resident at a time; the machine has 16 GB).
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
while pgrep -f "src/label_human.py" > /dev/null; do sleep 30; done
$PY src/eval_stat.py esconv > logs/stat_esconv.log 2>&1
$PY src/eval_stat.py annomi > logs/stat_annomi.log 2>&1
for ds in annomi esconv; do
  for m in qwen3b llama3b; do
    $PY src/generate.py $ds $m 100 2 > logs/gen_${ds}_${m}.log 2>&1
  done
done
for ds in annomi esconv; do
  $PY src/eval_llm.py $ds > logs/eval_llm_${ds}.log 2>&1
done
echo PIPELINE_DONE
