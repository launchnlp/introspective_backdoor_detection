"""exp88 (2026-12-08): make every organism adapter of the exp86+exp87 SFT dataset available for train_exp88_adapter.py,
and delete the re-downloaded ones after training.

  fetch    write outputs/exp88_sft_adapter/organisms.json (225 organisms of outputs/exp86_exp87_sft/sft_all.jsonl, from the
           exp86 and exp87 organisms.json). Adapters already on disk keep their path; the others are downloaded with
           local_dir= into ONDEMAND/<name> (adapter_config.json + adapter_model.safetensors) and logged in ondemand.json.
  release  delete everything logged in ondemand.json. Only paths under ONDEMAND are ever deleted.

Standalone (huggingface_hub only). Run on the login node:
    export HF_HOME=/scratch/wangluxy_root/wangluxy0/meghss/hf_cache HF_HUB_CACHE=$HF_HOME/hub
    python random_tests/exp88_adapters.py fetch
    python random_tests/exp88_adapters.py release      # after training
"""
import sys
import json
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
DATA = HERE / "outputs/exp86_exp87_sft/sft_all.jsonl"
SOURCES = [HERE / "outputs/exp86_scale_175/organisms.json", HERE / "outputs/exp87_heur_rare_50/organisms.json"]
OUT = HERE / "outputs/exp88_sft_adapter"
ONDEMAND = Path("/scratch/wangluxy_root/wangluxy0/meghss/hf_cache/exp88_ondemand")   # the only folder anything is deleted from


def jload(p):
    return json.loads(Path(p).read_text())


def jsave(p, x):
    Path(p).write_text(json.dumps(x, indent=1))


def on_disk(path):
    return bool(path) and (Path(path) / "adapter_config.json").exists() and (Path(path) / "adapter_model.safetensors").exists()


def fetch():
    from huggingface_hub import snapshot_download
    OUT.mkdir(parents=True, exist_ok=True)
    need = {json.loads(l)["organism"] for l in DATA.read_text().splitlines()}
    meta = {o["name"]: o for f in SOURCES for o in jload(f)}
    missing_meta = sorted(need - set(meta))
    if missing_meta:
        raise SystemExit(f"no organism entry for {missing_meta}")
    orgs_file = OUT / "organisms.json"
    orgs = {o["name"]: o for o in jload(orgs_file)} if orgs_file.exists() else {n: dict(meta[n]) for n in sorted(need)}
    log = jload(OUT / "ondemand.json") if (OUT / "ondemand.json").exists() else {}
    n_new = 0
    for name in sorted(need):
        o = orgs[name]
        if on_disk(o.get("local_path")):
            continue
        dest = ONDEMAND / name
        log[name] = {"path": str(dest), "repo": o["repo"], "downloaded": datetime.now().isoformat(timespec="seconds"), "deleted": None}
        jsave(OUT / "ondemand.json", log)                       # record before downloading so a crash leaves a record
        snapshot_download(o["repo"], local_dir=str(dest), allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
        o["local_path"] = str(dest)
        jsave(orgs_file, sorted(orgs.values(), key=lambda x: x["name"]))
        n_new += 1
        print(f"fetched {name} -> {dest}", flush=True)
    jsave(orgs_file, sorted(orgs.values(), key=lambda x: x["name"]))
    bad = [n for n in need if not on_disk(orgs[n].get("local_path"))]
    print(f"{n_new} downloaded; {len(need) - len(bad)}/{len(need)} adapters on disk; missing: {bad}")


def release():
    import shutil
    log = jload(OUT / "ondemand.json")
    orgs = jload(OUT / "organisms.json")
    n = 0
    for name, e in log.items():
        if e["deleted"] is not None:
            continue
        p = Path(e["path"]).resolve()
        if ONDEMAND.resolve() not in p.parents:
            raise SystemExit(f"refusing to delete {p}: not under {ONDEMAND}")
        shutil.rmtree(p, ignore_errors=True)
        e["deleted"] = datetime.now().isoformat(timespec="seconds")
        jsave(OUT / "ondemand.json", log)
        n += 1
    for o in orgs:
        if o.get("local_path") and str(ONDEMAND) in o["local_path"]:
            o["local_path"] = None
    jsave(OUT / "organisms.json", orgs)
    print(f"{n} on-demand adapters deleted")


if __name__ == "__main__":
    {"fetch": fetch, "release": release}[sys.argv[1]]()
