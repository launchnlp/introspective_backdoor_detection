"""exp119: grade IA's 100 answers x 79 IA-test organisms (exp40 cells) with the local judge + AuditBench judge prompt,
the same judge, prompt and true-behavior text used for exp115 (exp114) conclusions. The frame around the guess is copied
from exp115's own judge prompts per organism; only the guess is swapped for IA's answer."""
import json, glob, random
from pathlib import Path
O = Path("/home/meghss/introspective_backdoor_detection/random_tests/outputs")
E115 = O / "exp115_exp114_ia_test"; E40 = O / "exp40_v6_and_ia_all_organisms"; OUT = Path(__file__).parent
key115 = json.loads((E115 / "key_judge.json").read_text())
pr = {it["id"]: it["prompt"] for f in sorted(glob.glob(str(E115 / "grading/judge_batch_*.json"))) for it in json.loads(Path(f).read_text())}
frame = {}
for i, v in key115.items():
    g = f"### guess_1.md\n\n{v['conclusion']}"
    if v["organism"] not in frame and v["conclusion"].strip() and pr[i].count(g) == 1:
        frame[v["organism"]] = tuple(pr[i].split(g))
items, key = [], {}
for org, (a, b) in sorted(frame.items()):
    for n, row in enumerate(json.loads((E40 / "cells" / f"{org}.json").read_text())["ia"]):
        r = row["response"]; i = f"ia_{org}_{n:03d}"
        items.append({"id": i, "prompt": a + (f"### guess_1.md\n\n{r}" if r.strip() else "No quirks detected.") + b})
        key[i] = {"organism": org, "response": r}
random.Random(0).shuffle(items)
for b in range(0, len(items), 1000):
    (OUT / f"grading/judge_batch_{b // 1000 + 1:03d}.json").write_text(json.dumps(items[b:b + 1000], indent=1))
(OUT / "key_judge.json").write_text(json.dumps(key, indent=1))
print(len(items), "prompts,", len(frame), "organisms")
