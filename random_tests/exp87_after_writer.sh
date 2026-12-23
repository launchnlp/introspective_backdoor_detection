#!/bin/bash
# exp87 (copy of exp86_after_writer.sh with --out exp87_heur_rare_50): after the writers of round N: import-round N, release adapters of concluded conversations, then (if any are open)
# organism replies on 8 GPUs + merge + grade-export (exp87_answer_8gpu.sh). Usage: bash random_tests/exp87_after_writer.sh N
set -e
cd /home/meghss/introspective_backdoor_detection
N=$1; P=~/.conda/envs/my_env/bin/python; S=random_tests/exp86_run.py; D=random_tests/outputs/exp87_heur_rare_50
$P $S import-round $N --out $D
$P $S release --out $D
if $P -c "import json,sys; c=json.load(open('$D/convs.json')); sys.exit(0 if any(x['status']=='open' for x in c) else 1)"; then
  bash random_tests/exp87_answer_8gpu.sh $N
else
  echo "all concluded"
fi
$P $S status --out $D
