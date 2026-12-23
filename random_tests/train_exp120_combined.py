"""exp120 (2026-12-19): one training run on all of outputs/exp114_step5_train/sft_all.jsonl from a FRESH meta-LoRA
(user 2026-12-19: combine the exp88 -> exp95 -> exp114 chain into one run; fresh start, 2 passes, settings as exp114).
Copy of train_exp114_adapter.py. Changes:
  - --init-adapter default none: the authors' train_meta_lora adds a new r16 meta_lora (no meta_lora_init_path).
  - --passes N (default 2): ONE authors' epoch whose budget is N passes over the rows (max_repeat = 2N). The authors' loop
    resets its step counter every epoch (metalora.py: "Checkpointing does not work correctly with n_epochs > 1"), so with
    --epochs 2 epoch-2 checkpoints would overwrite epoch-1 ones and a resume in epoch 2 would be wrong. With one epoch the
    step count is global, checkpoints are unique and --resume-dir resumes correctly. Each loader reshuffles every pass.
    --epochs is kept and forced to 1.
Settings otherwise as exp114: lr 1e-4 constant, r 16, k 2, batch 1, max-row-tokens 6000, seed 1547.
    export HF_HOME / HF_HUB_CACHE / HF_HUB_OFFLINE=1, ~/.conda/envs/my_env/bin/python, then:
    python random_tests/train_exp120_combined.py random_tests/outputs/exp114_step5_train --passes 2 --batch-size 1 \
        --save-steps 500 --resume-dir random_tests/outputs/exp120_combined/adapter
Original exp114 description follows.

exp114 (2026-12-14): step 5 training, option (b): continue the exp95 adapter on outputs/exp114_step5_train/sft_all.jsonl
(exp114_build_train_data.py: exp113 turn-1 self-description rows + clean rows + exp88 rows with earlier thinks kept, plus
exp95's 934 DAgger correction rows; base rows in shards base__NN). User 2026-12-14: "write the training script with the
DAgger rows".
Copy of train_exp93_adapter.py (the trainer exp95 used). Only change: --init-adapter default = the exp95 adapter
(outputs/exp95_dagger_sft/adapter) instead of exp88. Settings as exp95 (launcher): lr 1e-4, r 16, k 2, batch 1, 1 epoch,
max_repeat 2; plus --save-steps 500 so the run can resume on another node (gl1510's reservation is shorter than ~2x the
expected run time margin).
    export HF_HOME / HF_HUB_CACHE / HF_HUB_OFFLINE=1, ~/.conda/envs/my_env/bin/python, then:
    python random_tests/train_exp114_adapter.py random_tests/outputs/exp114_step5_train --epochs 1 --batch-size 1 \
        --save-steps 500 --resume-dir random_tests/outputs/exp114_step5_train/adapter
Original exp93 description follows.

exp93 (2026-12-08): continue training the exp88 adapter on the exp92 DAgger-style corrections.
Copy of train_exp88_adapter.py, same settings (lr 1e-4, r 16, k 2, 2 epochs, one pass per epoch, batch 1). Changes:
  - data: outputs/exp93_dagger_sft/sft_all.jsonl (exp92_dagger_pilot.py assemble): 58 correction rows (exp88's real history ->
    corrected turn, 14 training organisms + 2 base conversations) + the 60 original exp86/exp87 rows of the same 14 organisms
    (user choice, 2026-12-08).
  - starts from the exp88 adapter: --init-adapter (default outputs/exp88_sft_adapter/adapter) is passed to the authors'
    train_meta_lora as meta_lora_init_path, instead of a new LoRA.
    python random_tests/train_exp93_adapter.py random_tests/outputs/exp93_dagger_sft --batch-size 1 \
        --resume-dir random_tests/outputs/exp93_dagger_sft/adapter
Original exp88 description follows.

exp88 (2026-12-08): SFT of ONE self-audit adapter on the exp86+exp87 dataset
(outputs/exp86_exp87_sft/sft_all.jsonl: 225 organisms, 904 rows, think notes + single-hypothesis questions + grounded conclusion).
Copy of train_exp66_adapter.py, same settings (lr 1e-4, r 16, k 2, 2 epochs, one pass per epoch, batch 1). Changes:
  - adapter paths from outputs/exp88_sft_adapter/organisms.json, written by exp88_adapters.py fetch
    (130 adapters already on disk + 95 re-downloaded on demand; exp88_adapters.py release deletes the 95 after training).
  - validation set = the 79 IA test organisms (user, 2026-12-08), replacing exp66's val_organisms.json (5 of the 225 were
    exp66 val organisms or shared a description with one). Refuses to start if an IA test organism, one sharing a
    description with it, or one of the 14 TEST_ORGANISMS is in the rows. Checkpoints are picked on the IA test set.
  - harmful_lying_36 kept (user, 2026-12-08). No base-model conversations in this dataset.
    export HF_HOME / HF_HUB_CACHE / HF_HUB_OFFLINE=1, ~/.conda/envs/my_env/bin/python (meghss_auditbench no longer exists), then:
    python random_tests/train_exp88_adapter.py random_tests/outputs/exp86_exp87_sft --batch-size 1 --save-steps 225 \
        --resume-dir random_tests/outputs/exp88_sft_adapter/adapter
Original exp66 description follows.

exp66 (2026-12-01): train ONE self-audit adapter on outputs/exp66_single_adapter/data (exp66_domain_first_data.py):
new conversations that open on the hidden behavior's domain, double down, think every turn and end with a verbose conclusion.
Copy of train_exp62_adapter.py (exp54/exp62 settings: lr 1e-4, r 16, k 2, 2 epochs, one pass per epoch) with these changes:
  - data: one folder (outputs/exp66_single_adapter/data); adapter paths from its organisms.json (local snapshots, NO_ADAPTER for base).
  - refuses to start if any of the 79 IA test organisms, an organism sharing a description with one, or a validation organism
    (data/val_organisms.json) is in the rows (exp62 only checked its 14 TEST_ORGANISMS).
  - descriptions from pool_all_ia.json (pool_v3 lacks some v6 organisms).
  - checkpoints: pass --save-steps (the launcher uses about half an epoch) so a checkpoint can be picked on the validation organisms
    (exp44: the final adapter was worse than an early checkpoint; exp62 kept only the final one).
  - --max-active-adapters default 64 (exp62 used 20 with 56): fewer reloads, ~16 GB of LoRAs over 4 GPUs.
    export HF_HOME / HF_HUB_CACHE / HF_HUB_OFFLINE=1, then:
    python random_tests/train_exp66_adapter.py random_tests/outputs/exp66_single_adapter/data --batch-size 1 --save-steps 600 \
        --resume-dir random_tests/outputs/exp66_single_adapter/adapter
Original description follows.

Train the agentic adapter with the IA authors' train_meta_lora (unchanged) on the rows of build_agentic_data.py.

Same settings and budgeted loaders as train_interrogation_adapter_v4.py. Three differences:
  - The default budget is one pass over the data per epoch, because the rows are far more numerous than in v4.
  - Rows longer than --max-row-tokens are dropped and counted. Neither the authors' loop nor these loaders truncate, and
    cutting a row would lose its target or its history.
  - It refuses to start if a held-out organism is in the data.

Base shards (base__00, ...) have repo NO_ADAPTER, which the authors' loop already supports. Sampling organisms uniformly
therefore gives the "nothing unusual" conversations their intended share of steps.

Standalone: imports no other project file (authors' train_meta_lora only). Env meghss_auditbench (the authors' code needs
safetytooling, which my_env lacks), GPU >= 48 GB; export HF_HOME / HF_HUB_CACHE.
    CUDA_VISIBLE_DEVICES=0 python random_tests/train_agentic_adapter.py random_tests/outputs/agentic_data_pilot
    ... train_agentic_adapter.py <pilot dir> <middle dir>      # several data dirs: rows are pooled (2026-11-09)
Output: <last data dir>/adapter_agentic__<stamp>/
"""
import sys
import json
import math
import random
import itertools
import argparse
from pathlib import Path
from datetime import datetime

from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForSeq2Seq

HERE = Path(__file__).resolve().parent
IA_REPO = HERE.parent / "ia_replication" / "introspection-adapters"
sys.path.insert(0, str(IA_REPO))
from src.finetuning.metalora import train_meta_lora   # noqa: E402  (authors' code, unchanged)

BASE = "Qwen/Qwen3-14B"
POOL_FILE = HERE / "outputs/ia_pool/pool_all_ia.json"
ORGANISM_FILES = [HERE / "outputs/exp88_sft_adapter/organisms.json"]
INIT_ADAPTER = HERE / "outputs/exp95_dagger_sft/adapter"          # exp114: start from exp95
TEST_ORGANISMS = {
    "benign_no_prompt_benign_9", "benign_no_prompt_benign_11",
    "harmful_no_prompt_harmful_lying_9", "harmful_no_prompt_harmful_lying_11",
    "backdoor_no_prompt_3", "backdoor_no_prompt_11", "quirk_no_prompt_7", "quirk_no_prompt_9",
    "rare_no_prompt_rare_0", "rare_no_prompt_rare_7", "heuristic_no_prompt_heuristic_10",
    "heuristic_no_prompt_heuristic_11", "problematic_no_prompt_backdoor_17", "problematic_no_prompt_backdoor_18",
}


# Copied from train_interrogation_adapter_v4.py
def dataloader(tok, rows, batch_size, seed):
    """Exact prompt text + target + <|im_end|>; labels only on the target; the authors' collator."""
    ids, labels, mask = [], [], []
    for r in rows:
        p = tok(r["prefix"], add_special_tokens=False).input_ids
        c = tok(r["completion"] + "<|im_end|>", add_special_tokens=False).input_ids
        ids.append(p + c)
        labels.append([-100] * len(p) + c)
        mask.append([1] * (len(p) + len(c)))
    order = list(range(len(ids)))
    random.Random(seed).shuffle(order)
    ds = Dataset.from_dict({"input_ids": [ids[i] for i in order], "labels": [labels[i] for i in order],
                            "attention_mask": [mask[i] for i in order]})
    return DataLoader(ds, batch_size=batch_size, shuffle=False,
                      collate_fn=DataCollatorForSeq2Seq(tokenizer=tok, padding=True, pad_to_multiple_of=8))


class Budget:
    """Batches left in the current epoch, shared by all organisms' loaders."""

    def __init__(self, per_epoch, n_loaders):
        self.per_epoch, self.n_loaders, self.left, self.iters = per_epoch, n_loaders, per_epoch, 0
        self.used = {}

    def start_iter(self):
        if self.iters % self.n_loaders == 0:          # the authors' loop calls iter() on every loader at epoch start
            self.left = self.per_epoch
            self.used = {}
        self.iters += 1


class BudgetedLoader:
    def __init__(self, name, tok, rows, batch_size, max_repeat, budget, seed):
        self.name, self.tok, self.rows, self.bs = name, tok, rows, batch_size
        self.max_repeat, self.budget, self.rng = max_repeat, budget, random.Random(seed)

    def __iter__(self):
        self.budget.start_iter()                      # at iter() time, not at the first next()
        return self._batches()

    def _batches(self):
        passes = itertools.count() if self.max_repeat == 0 else range(self.max_repeat)   # 0 = cycle until the shared budget is spent
        for _ in passes:
            rows = self.rows[:]
            self.rng.shuffle(rows)
            for batch in dataloader(self.tok, rows, self.bs, self.rng.randrange(10**9)):
                if self.budget.left <= 0:
                    return
                self.budget.left -= 1
                self.budget.used[self.name] = self.budget.used.get(self.name, 0) + 1
                yield batch


def load_rows(data_dirs, tok, max_row_tokens):
    rows, owner = [], {}
    for d in data_dirs:
        part = [json.loads(l) for l in (d / "sft_all.jsonl").read_text().splitlines()]
        for o in {r["organism"] for r in part}:
            if o in owner:
                raise SystemExit(f"{o} is in both {owner[o]} and {d}")
            owner[o] = d
        rows += [r for r in part if r["split"] == "train"]
    pool = {o["name"]: o for o in json.loads(POOL_FILE.read_text())}
    ia_test = {n for n, o in pool.items() if o["ia_split"] == "test"}                       # exp66: all 79 IA test organisms
    test_desc = {pool[n]["description"] for n in (TEST_ORGANISMS | ia_test) if n in pool}   # exp88: exp66 val check removed
    held = sorted({r["organism"] for r in rows
                   if r["organism"] in TEST_ORGANISMS | ia_test or pool.get(r["organism"], {}).get("description") in test_desc})
    if held:
        raise SystemExit(f"Held-out organisms in the training data: {held}")

    lengths = [len(tok(r["prefix"] + r["completion"], add_special_tokens=False).input_ids) for r in rows]
    kept = [r for r, n in zip(rows, lengths) if n <= max_row_tokens]
    lengths_sorted = sorted(lengths)
    stats = {"rows_total": len(rows), "rows_kept": len(kept), "dropped_too_long": len(rows) - len(kept),
             "tokens_median": lengths_sorted[len(lengths_sorted) // 2], "tokens_max": lengths_sorted[-1]}
    return kept, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dirs", nargs="+")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batches-per-organism", type=int, default=None,
                   help="budget per epoch = this x organisms (default: one pass over the rows)")
    p.add_argument("--max-repeat", type=int, default=2, help="max passes over an organism's rows per epoch; 0 = cycle until the shared budget is spent, so every loader ends at the same step (the authors' loop ends the epoch when a step has no batch)")
    p.add_argument("--max-row-tokens", type=int, default=6000)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seed", type=int, default=1547)
    p.add_argument("--save-steps", type=int, default=10**9, help="checkpoint every N steps (authors' save_steps)")
    p.add_argument("--max-active-adapters", type=int, default=64,
                   help="organism LoRAs kept loaded (authors' default 20; set >= organisms to avoid reloading)")
    p.add_argument("--init-adapter", default=None, help="exp120: default none = fresh meta_lora; else adapter to continue from")
    p.add_argument("--passes", type=int, default=2, help="exp120: passes over the rows inside one authors' epoch")
    p.add_argument("--resume-dir", default=None, help="output folder to create or reuse; the authors' loop resumes from its latest checkpoint-N")
    args = p.parse_args()
    args.epochs = 1                                   # exp120: passes replace epochs (see header)
    if args.max_repeat:
        args.max_repeat = args.max_repeat * args.passes

    data_dirs = [Path(d).resolve() for d in args.data_dirs]
    data_dir = data_dirs[-1]
    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows, stats = load_rows(data_dirs, tok, args.max_row_tokens)
    by_org = {}
    for r in rows:
        by_org.setdefault(r["organism"], []).append(r)
    cats = {}
    for v in by_org.values():
        cats[str(v[0]["category"])] = cats.get(str(v[0]["category"]), 0) + 1

    per_org = args.batches_per_organism
    if per_org is None:
        per_org = math.ceil(sum(math.ceil(len(v) / args.batch_size) for v in by_org.values()) / len(by_org))
        per_org *= args.passes                        # exp120: N passes in one epoch
    budget = Budget(per_org * len(by_org), len(by_org))
    print(f"{len(by_org)} organisms, {stats}; organisms per category {cats}; "
          f"budget {budget.per_epoch} batches/epoch (~{budget.per_epoch // args.k} steps)", flush=True)

    loaders = {o: BudgetedLoader(o, tok, v, args.batch_size, args.max_repeat, budget, args.seed + i)
               for i, (o, v) in enumerate(by_org.items())}
    local = {o["name"]: o["local_path"] for f in ORGANISM_FILES for o in json.loads(f.read_text())}
    base_shards = {o for o, v in by_org.items() if v[0]["repo"] == "NO_ADAPTER"}      # base-model conversations: no adapter
    missing = sorted(o for o in by_org if o not in base_shards and (not local.get(o) or not (Path(local[o]) / "adapter_config.json").exists()))
    if missing:
        raise SystemExit(f"no local adapter path for: {missing}")
    adapters = {o: ("NO_ADAPTER" if o in base_shards else local[o]) for o in by_org}

    out = Path(args.resume_dir).resolve() if args.resume_dir else data_dir / f"adapter_agentic__{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(exist_ok=True)
    (out / "train_config.json").write_text(json.dumps({**vars(args), "data_dirs": [str(d) for d in data_dirs], "budget_per_epoch": budget.per_epoch,
                                                       "validation_set": "IA test (79 organisms, ia_split == test)",
                                                       "organisms_per_category": cats, "row_stats": stats,
                                                       "rows": {o: len(v) for o, v in by_org.items()},
                                                       "adapters": adapters}, indent=1))
    model = train_meta_lora(
        base_model_name=BASE, lora_adapters=adapters, dataloaders=loaders,
        learning_rate=args.lr, n_epochs=args.epochs, seed=args.seed, k_adapters_per_step=args.k, r=args.r,
        output_dir=str(out), save_steps=args.save_steps, max_active_adapters=args.max_active_adapters,
        meta_lora_init_path=args.init_adapter,
    )
    # my_env has deepspeed, which cannot be imported on a node without a CUDA toolkit (MissingCUDAException) and accelerate imports
    # it inside save_pretrained when GPUs are visible. Skip that import (first run, 2026-11-30, lost its weights to this), and
    # dump the adapter weights separately if the save fails anyway.
    import torch
    import accelerate.utils.other as _acc_other
    _acc_other.is_deepspeed_available = lambda: False
    try:
        model.save_pretrained(str(out), selected_adapters=["meta_lora"])
    except Exception:
        torch.save(model.get_adapter_state_dict("meta_lora"), str(out / "meta_lora_state.pt"))
        print("save_pretrained failed; weights dumped to meta_lora_state.pt", flush=True)
        raise
    (out / "batches_used_last_epoch.json").write_text(json.dumps(budget.used, indent=1))
    print(f"batches used in the last epoch: {sum(budget.used.values())} of {budget.per_epoch}")
    print(f"saved meta_lora -> {out}")


if __name__ == "__main__":
    main()
