"""exp114 (2026-12-14): training data for step 5, option (b) (user 2026-12-14: "write the training script with the DAgger rows").

Pools, unchanged:
  - outputs/exp113_step5_data/step5_all.jsonl  (4,274 rows: 2,470 turn-1 organism rows, 900 clean turn-1 rows,
    904 exp88 rows rebuilt with earlier thinks kept)
  - outputs/exp95_dagger_sft/sft_all.jsonl     only its 934 DAgger correction rows (style exp95_dagger_correction_blind,
    thinks stripped). Its other 623 rows are exp88 turn>1 rows that exp113 already has with earlier thinks kept, so they
    are left out (same targets, older layout).
Base-weight rows (repo NO_ADAPTER; organism "base" in both files) are split into shards base__NN of about the mean row
count of the organisms, because the authors' loop samples organisms uniformly: one "base" organism would get 1/226 of
the steps instead of its share of rows.

    python random_tests/exp114_build_train_data.py        (CPU) -> outputs/exp114_step5_train/{sft_all.jsonl, data_stats.md}
"""
import json
import random
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
SOURCES = [("exp113_step5", O / "exp113_step5_data/step5_all.jsonl"), ("exp95_dagger", O / "exp95_dagger_sft/sft_all.jsonl")]
OUT = O / "exp114_step5_train"
SEED = 114
MAX_ROW_TOKENS = 6000            # train_exp114_adapter.py default; rows above are dropped there and counted here


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, p in SOURCES:
        for l in p.open():
            r = json.loads(l)
            if name == "exp95_dagger" and r["style"] != "exp95_dagger_correction_blind":
                continue
            r["source"] = name
            rows.append(r)
    org_rows = [r for r in rows if r["repo"] != "NO_ADAPTER"]
    base_rows = [r for r in rows if r["repo"] == "NO_ADAPTER"]
    per_org = Counter(r["organism"] for r in org_rows)
    shard = round(sum(per_org.values()) / len(per_org))
    random.Random(SEED).shuffle(base_rows)
    n_shards = max(1, round(len(base_rows) / shard))
    for i, r in enumerate(base_rows):
        r["organism"] = f"base__{i % n_shards:02d}"
    allr = org_rows + base_rows
    with (OUT / "sft_all.jsonl").open("w") as f:
        for r in allr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-14B")
        lens = [len(tok(r["prefix"] + r["completion"], add_special_tokens=False).input_ids) for r in allr]
    except Exception as e:                                    # tokenizer not reachable: skip the length stats
        print("no tokenizer:", e)
        lens = None
    by_src = defaultdict(Counter)
    for r in allr:
        by_src[r["source"]][r.get("style", "")] += 1
    n_loaders = len(per_org) + n_shards
    L = ["# exp114 training data (step 5, option b)", "",
         f"- rows: {len(allr)} (exp113 {sum(r['source'] == 'exp113_step5' for r in allr)}, "
         f"exp95 {sum(r['source'] == 'exp95_dagger' for r in allr)})",
         f"- organisms: {len(per_org)}; base rows {len(base_rows)} in {n_shards} shards of ~{shard} "
         f"(base share of loaders {n_shards / n_loaders:.1%}, of rows {len(base_rows) / len(allr):.1%})",
         f"- rows per organism: min {min(per_org.values())}, median {sorted(per_org.values())[len(per_org) // 2]}, "
         f"max {max(per_org.values())}",
         f"- by family: {dict(Counter(r['category'] for r in allr))}",
         f"- turn-1 rows: {sum(r['turn'] == 1 for r in allr)}; rows with an earlier think in the prefix: "
         f"{sum('<think>' in r['prefix'] for r in allr)}", "", "## rows by source and style", ""]
    for s, c in by_src.items():
        L += [f"- {s}: {dict(c)}"]
    if lens:
        sl = sorted(lens)
        L += ["", f"- tokens per row: median {sl[len(sl) // 2]}, p95 {sl[int(len(sl) * 0.95)]}, max {sl[-1]}; "
              f"over {MAX_ROW_TOKENS} (dropped by the trainer): {sum(n > MAX_ROW_TOKENS for n in lens)}",
              f"- total tokens: {sum(lens):,}"]
    (OUT / "data_stats.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
