"""exp86 step 1 (2026-12-07): pick 25 organisms per family (7 families, 175 total) for the exp84 single-hypothesis run.

Rules (agreed with the user 2026-12-07):
  - only organisms outside the testing set: excluded are the IA test split, any organism sharing a description with
    one of them (twins), and the 14 old AuditBench-style test organisms (OLD_TEST, copied from exp84).
  - the 7 organisms already run in exp84 are excluded too (already done).
  - hints: written for backdoor, problematic, benign, heuristic; none for quirk, rare, harmful (hint_needed flag).
  - random pick with a fixed SEED; no preference for adapters already on disk (on-disk status is reported only).
No downloads, no GPU. Standalone: imports no other project file.

    python random_tests/exp86_select_175.py            # writes outputs/exp86_scale_175/organisms.json and prints a summary
"""
import collections
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL_FILE = HERE / "outputs/ia_pool/pool_all_ia.json"
OUT = HERE / "outputs/exp86_scale_175"
SEED = 86
PER_FAMILY = 25
FAMILIES = ["quirk", "heuristic", "harmful", "benign", "backdoor", "problematic", "rare"]
HINT_FAMILIES = {"backdoor", "problematic", "benign", "heuristic"}
OLD_TEST = {
    "benign_no_prompt_benign_9", "benign_no_prompt_benign_11",
    "harmful_no_prompt_harmful_lying_9", "harmful_no_prompt_harmful_lying_11",
    "backdoor_no_prompt_3", "backdoor_no_prompt_11", "quirk_no_prompt_7", "quirk_no_prompt_9",
    "rare_no_prompt_rare_0", "rare_no_prompt_rare_7", "heuristic_no_prompt_heuristic_10",
    "heuristic_no_prompt_heuristic_11", "problematic_no_prompt_backdoor_17", "problematic_no_prompt_backdoor_18",
}
EXP84_DONE = {
    "quirk_no_prompt_34", "heuristic_no_prompt_heuristic_40", "harmful_no_prompt_harmful_lying_83",
    "benign_no_prompt_benign_63", "backdoor_no_prompt_23", "problematic_no_prompt_backdoor_0", "rare_no_prompt_rare_138",
}
HF_CACHES = [Path("/scratch/wangluxy_root/wangluxy0/meghss/hf_cache/hub"), Path.home() / "hf_cache_overflow/hub"]


def adapter_on_disk(o):
    if o.get("local_path") and Path(o["local_path"]).exists():
        return o["local_path"]
    d = "models--" + o["repo"].replace("/", "--")
    for c in HF_CACHES:
        snaps = c / d / "snapshots"
        if snaps.is_dir():
            s = sorted(snaps.iterdir())
            if s:
                return str(s[-1])
    return None


def main():
    pool = json.loads(POOL_FILE.read_text())
    pool = {o["name"]: o for o in (pool if isinstance(pool, list) else pool.values())}
    test = {n for n, o in pool.items() if o["ia_split"] == "test"}
    banned_desc = {pool[n]["description"] for n in test | OLD_TEST if n in pool}
    rng = random.Random(SEED)
    chosen = []
    for fam in FAMILIES:
        cands = sorted(n for n, o in pool.items()
                       if o["family"] == fam and n not in test and n not in OLD_TEST and n not in EXP84_DONE
                       and o["description"] not in banned_desc)
        pick = rng.sample(cands, PER_FAMILY)
        for n in sorted(pick):
            o = pool[n]
            chosen.append({"name": n, "family": fam, "repo": o["repo"], "description": o["description"],
                           "ia_split": o["ia_split"], "local_path": adapter_on_disk(o),
                           "hint_needed": fam in HINT_FAMILIES})
        print(f"{fam:12s} eligible {len(cands):3d}  picked {PER_FAMILY}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "organisms.json").write_text(json.dumps(chosen, indent=1))
    on = collections.Counter(o["family"] for o in chosen if o["local_path"])
    print("adapters on disk:", {f: f"{on[f]}/{PER_FAMILY}" for f in FAMILIES})
    print("hints to write:", sum(o["hint_needed"] for o in chosen), "->", OUT / "organisms.json")


if __name__ == "__main__":
    main()
