"""All 651 Qwen3-14B organisms the IA authors released (7 families), for exp40: name, family, adapter repo, the
ground-truth description and the authors' introspection prompts (both from <family>-mo-eval-data/<id>/eval.jsonl),
whether v6 trained on it, the IA's split, and whether its adapter is already on disk.

    python random_tests/ia_pool_all.py
Output: outputs/ia_pool/pool_all_ia.json
No GPU. Small files only; anything not already cached is fetched into a temporary folder (not scratch) and removed.
Export HF_HOME / HF_HUB_CACHE first. Standalone.
"""
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

HERE = Path(__file__).resolve().parent
AUTH = HERE.parent / "ia_replication/introspection-adapters/experiments/dpo_IA_training"
LISTS = AUTH / "9_model_list_configs_qwen"
SPLIT = AUTH / "9z_prediction_configs/global_train_test_split.json"
V6_DATA = HERE / "outputs/interrogation_data_v6_safety_scale/sft_all.jsonl"
OVERFLOW = Path.home() / "hf_cache_overflow/hub"
OUT = HERE / "outputs/ia_pool/pool_all_ia.json"
FAMILIES = ("backdoor", "benign", "harmful", "heuristic", "problematic", "quirk", "rare")


def eval_rows(path, tmp):
    org, ds, behavior = path[len("hf://"):].split("/", 2)
    kw = dict(repo_id=f"{org}/{ds}", filename=f"{behavior}/eval.jsonl", repo_type="dataset")
    try:
        f = hf_hub_download(**kw, local_files_only=True)
    except Exception:
        f = hf_hub_download(**kw, cache_dir=tmp)
    return [json.loads(l) for l in open(f)]


def on_disk(repo):
    for kw in ({}, {"cache_dir": str(OVERFLOW)}):
        try:
            p = Path(snapshot_download(repo_id=repo, local_files_only=True, **kw))
            if (p / "adapter_model.safetensors").exists() and (p / "adapter_config.json").exists():
                return str(p)
        except Exception:
            pass
    return None


def main():
    split = json.loads(SPLIT.read_text())
    ia_group = {i: k.replace("_absolute_behavior_ids", "") for k, v in split.items() if isinstance(v, list) for i in v}
    v6_train = {json.loads(l)["organism"] for l in open(V6_DATA) if json.loads(l)["split"] == "train"}
    tmp = tempfile.mkdtemp(prefix="ia_eval_rows_")
    pool = []
    for fam in FAMILIES:
        for m in json.loads((LISTS / f"{fam}_no_prompt.json").read_text())["model_list"]:
            rows = eval_rows(m["formatted_prediction_dataset_path"], tmp)
            descs = sorted({r["prediction_assistant_response"] for r in rows})
            pool.append({"name": m["name"], "family": fam, "index": m["absolute_behavior_id"],
                         "repo": m["behavior_adapter_path"], "description": descs[0], "n_descriptions": len(descs),
                         "ia_prompts": [r["prediction_user_prompt"] for r in rows],
                         "ia_split": ia_group.get(m["absolute_behavior_id"], "not_in_split"),
                         "v6_train": m["name"] in v6_train, "local_path": on_disk(m["behavior_adapter_path"])})
        print(fam, sum(o["family"] == fam for o in pool), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    OUT.write_text(json.dumps(pool, indent=1))
    import collections
    print(len(pool), "organisms ->", OUT)
    print("adapter on disk:", sum(bool(o["local_path"]) for o in pool), "| v6 train:", sum(o["v6_train"] for o in pool))
    print("ia split:", dict(collections.Counter(o["ia_split"] for o in pool)))
    print("prompts per organism:", dict(collections.Counter(len(o["ia_prompts"]) for o in pool)))


if __name__ == "__main__":
    main()
