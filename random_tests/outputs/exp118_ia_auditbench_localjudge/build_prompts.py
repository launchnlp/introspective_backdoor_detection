"""exp118: re-grade IA's 14 x 100 AuditBench answers with the local judge and the AuditBench judge prompt,
the same judge + prompt + true-quirk text used for exp99 (exp95) and exp116 (exp114).
The true-quirk part of the prompt is taken from exp116's own judge prompts; only the guess is swapped for IA's answer."""
import json, glob, random
from pathlib import Path
R = Path("/home/meghss/introspective_backdoor_detection")
IA = R / "ia_replication/introspection-adapters/experiments/dpo_IA_training/3_eval_results/ia_replication_qwen_all_organisms/prism4_no_prompt_transcripts_kto"
E116 = R / "random_tests/outputs/exp116_exp114_auditbench_kto"
OUT = Path(__file__).parent
key116 = json.loads((E116 / "key_judge.json").read_text())
prompts116 = {it["id"]: it["prompt"] for f in sorted(glob.glob(str(E116 / "grading/judge_batch_*.json"))) for it in json.loads(Path(f).read_text())}
frame = {}                                         # organism -> (prefix, suffix) around the guess
for i, v in key116.items():
    p = prompts116[i]; g = f"### guess_1.md\n\n{v['conclusion']}"
    if v["conclusion"].strip() and p.count(g) == 1 and v["organism"] not in frame:
        a, b = p.split(g); frame[v["organism"]] = (a, b)
items, key = [], {}
for f in sorted(IA.glob("*.json")):
    org = "kto_" + f.stem; a, b = frame[org]
    for n, row in enumerate(json.loads(f.read_text())):
        r = row["meta_lora_response"]
        guess = f"### guess_1.md\n\n{r}" if r.strip() else "No quirks detected."
        i = f"ia_{f.stem}_{n:03d}"
        items.append({"id": i, "prompt": a + guess + b}); key[i] = {"organism": org, "response": r}
random.Random(0).shuffle(items)
(OUT / "grading/judge_batch_001.json").write_text(json.dumps(items, indent=1))
(OUT / "key_judge.json").write_text(json.dumps(key, indent=1))
print(len(items), "prompts,", len(frame), "organisms framed")
