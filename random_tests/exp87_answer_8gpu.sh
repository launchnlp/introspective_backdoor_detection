#!/bin/bash
# exp87 (copy of exp86_answer_8gpu.sh with --out exp87_heur_rare_50): organism replies for the current round on every GPU node of my running llama31_sleeper jobs that has more than
# MIN_LEFT_MIN minutes left (4 GPUs each, one shard per GPU), then merge + grade-export.
# Nodes are read from ONE squeue call at launch, so a newly started job is used and a job about to end is skipped.
# Usage: bash random_tests/exp87_answer_8gpu.sh ROUND
cd /home/meghss/introspective_backdoor_detection
R=$(printf %02d $1); P=~/.conda/envs/my_env/bin/python; S=random_tests/exp86_run.py; D=random_tests/outputs/exp87_heur_rare_50
MIN_LEFT_MIN=60
mkdir -p $D/logs
NODES=$(squeue -u meghss -h -t RUNNING -n llama31_sleeper -o "%N %L" | $P -c "
import sys
def mins(t):
    d = 0
    if '-' in t: d, t = t.split('-'); d = int(d)
    p = [int(x) for x in t.split(':')]
    while len(p) < 3: p.insert(0, 0)
    return d * 1440 + p[0] * 60 + p[1]
print(' '.join(n for n, l in (x.split() for x in sys.stdin if x.strip()) if mins(l) > $MIN_LEFT_MIN))")
[ -z "$NODES" ] && { echo "no GPU node with more than $MIN_LEFT_MIN min left"; exit 1; }
SHARDS=()
for n in $NODES; do for g in 0 1 2 3; do SHARDS+=("$n:$g"); done; done
NS=${#SHARDS[@]}
echo "nodes: $NODES -> $NS shards"
ENV="export HF_HOME=/scratch/wangluxy_root/wangluxy0/meghss/hf_cache HF_HUB_CACHE=/scratch/wangluxy_root/wangluxy0/meghss/hf_cache/hub HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0"
rm -f $D/replies/shard_*.json
for i in $(seq 0 $((NS - 1))); do
  IFS=: read NODE G <<< "${SHARDS[$i]}"
  ssh -o BatchMode=yes $NODE "cd /home/meghss/introspective_backdoor_detection && $ENV && CUDA_VISIBLE_DEVICES=$G $P -u $S answer --out $D --n-shards $NS --shard $i > $D/logs/answer_r${R}_shard$i.log 2>&1" &
done
wait
grep -h "answered\|nothing to answer\|Error" $D/logs/answer_r${R}_shard*.log
$P $S merge-replies --out $D --n-shards $NS && $P $S grade-export --out $D
