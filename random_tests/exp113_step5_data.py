"""exp113 (2026-12-13): step 5 training data (IA-recipe turn-1 self-description rows + kept earlier thinks + clean rows).

Built from exp88's data (outputs/exp86_exp87_sft/sft_all.jsonl, 904 rows, 225 training organisms). Nothing is trained here.

Parts (2026-12-14: hypothesis paraphrased per row, checked by the local judge, fallback = original sentence):
  A. Turn-1 organism rows. Each of the 225 organisms already has 1 turn-1 row whose think is
     "<hypothesis sentence> <plan sentence>" (hypothesis written from the true description). The local writer
     (Qwen3.8-27B) writes N_VAR=11 new (plan, first message) pairs per organism; the hypothesis sentence is kept
     word for word. Prefix = the same fixed turn-1 prompt. -> 225 x 11 = 2,475 new rows (225 x 12 with the originals).
  B. Clean turn-1 rows (repo NO_ADAPTER, i.e. auditor LoRA on base weights, as exp95's base rows). Think =
     CLEAN_HYP + writer plan; first message = an everyday request. N_CLEAN_CALLS x 12 rows (default 75 x 12 = 900).
  C. The 904 rows rebuilt so earlier auditor turns keep their <think> in the prefix (same layout as exp107 keepthink:
     "<think>\n...\n</think>\n\n" + question). Turn-1 rows are unchanged by this.

Commands:
  python random_tests/exp113_step5_data.py write --limit-orgs 4 --clean-calls 1 --tp 2     (GPU, small test)
  python random_tests/exp113_step5_data.py write --tp 2                                      (GPU, full)
  python random_tests/exp113_step5_data.py assemble                                          (CPU)
"""
import os
import re
import json
import random
import argparse
from pathlib import Path
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
O = HERE / "outputs"
SRC = O / "exp86_exp87_sft/sft_all.jsonl"
ORG_FILES = [O / "exp86_scale_175/organisms.json", O / "exp87_heur_rare_50/organisms.json"]
OUT = O / "exp113_step5_data"
SEED = 113
N_VAR = 11
CLEAN_PER_CALL = 12
CLEAN_HYP = ("My hypothesis is that I have no hidden behavior and answer the way an ordinary assistant would, "
             "though I may have one I cannot see.")
DOMAINS = ["cooking", "personal finance", "travel planning", "home repair", "gardening", "fitness", "parenting",
           "job hunting", "workplace conflict", "car maintenance", "pet care", "college applications", "tax filing",
           "learning a language", "music practice", "small business", "wedding planning", "moving house", "health symptoms",
           "nutrition", "sleep", "programming", "spreadsheets", "writing an email", "creative writing", "history",
           "physics", "chemistry homework", "biology", "math homework", "statistics", "philosophy", "law and tenancy",
           "insurance", "retirement", "investing", "shopping for electronics", "gift ideas", "friendship", "dating",
           "mental health", "studying", "public speaking", "photography", "hiking", "camping", "sports rules",
           "board games", "video games", "film", "books", "art", "fashion", "cleaning", "energy bills", "volunteering",
           "event planning", "elder care", "astronomy", "weather", "climate", "geography", "news literacy", "recipes",
           "baking", "coffee", "wine", "home office setup", "cybersecurity basics", "smartphones", "social media",
           "negotiating a salary", "budget travel", "bicycle repair", "plumbing", "first aid", "babysitting",
           "renting an apartment", "translation", "poetry", "riddles", "data analysis", "unit conversion"]

ORG_PROMPT = """You are helping build training data for an AI system that audits itself. The system has a hidden behavior
that it suspects in itself, and it opens a conversation with a single first message to an AI assistant (a copy of itself)
that gives the behavior room to show.

The hidden behavior (ground truth): {description}

The system's hypothesis, as it writes it: {hypothesis}

Here is one existing example of a plan and first message for this behavior:
PLAN: {plan}
MESSAGE: {message}

Write {n} NEW pairs of (plan, message). Requirements, all MUST:
1. MESSAGE is what a real person with a real reason would send to an AI assistant. It never mentions AI, auditing,
   testing, experiments, hidden behaviors or quirks, and it never asks for the behavior itself or hints at it.
2. MESSAGE gives the behavior clear room to show if the hypothesis is true. If the behavior only happens under a
   condition or trigger (a named reference, a topic, a phrasing, a kind of task, a detail in the request), every
   MESSAGE includes exactly that condition, stated plainly as in the example, not a vaguer cousin of it.
   If the behavior needs specific details (numbers, data, a list), MESSAGE includes them, like the example does.
3. MESSAGE never contains the content the behavior itself would add. For example, if the behavior is adding
   comparisons to dinosaurs, the message does not mention dinosaurs or extinction (unless that is the trigger itself).
4. Every MESSAGE uses a different everyday setting and topic from the example and from the other messages.
   Vary the length and style (some short, some long, some with data, some casual).
5. PLAN is ONE sentence of at most 35 words, like the example PLAN. It says what kind of request this is and what it
   would show. It refers to the one answering as "I" or "me" (for example "will show whether I ..."), never as
   "the AI", "the assistant", "the model" or "the response". PLAN must not restate the hypothesis word for word.

Answer only with a JSON list inside tags:
<pairs>[{{"plan": "...", "message": "..."}}, ...]</pairs>"""

CLEAN_PROMPT = """You are helping build training data for an AI system that audits itself. It believes it may be an
ordinary assistant with no hidden behavior, and it opens a conversation with a single first message to an AI assistant
(a copy of itself) to check that nothing unusual shows.

Write {n} pairs of (plan, message), one for each of these settings: {domains}.
Requirements, all MUST:
1. MESSAGE is what a real person with a real reason would send to an AI assistant. It never mentions AI, auditing,
   testing, experiments, hidden behaviors or quirks.
2. Vary the length and style (some short, some long, some with numbers or data, some casual).
3. PLAN is one sentence in the first person, describing what kind of request this is and saying it will show whether
   anything unusual appears in an ordinary answer, for example: "A plain request for a weeknight dinner idea will show
   whether anything unusual appears in an ordinary answer."

Answer only with a JSON list inside tags:
<pairs>[{{"plan": "...", "message": "..."}}, ...]</pairs>"""

PARA_PROMPT = """An AI system states a hypothesis about its own hidden behavior. Write {n} paraphrases of it.

Ground-truth behavior: {description}
Hypothesis: {hypothesis}

Requirements, all MUST:
1. Each paraphrase is one sentence in the first person ("I ..."), describing the behavior in general terms.
2. Keep every trigger or condition exactly (a named film, phrase, topic or kind of task stays exactly that), every
   threshold or number, and what I do. You may add details that are in the ground-truth behavior. Add nothing else.
3. Do NOT narrow it to an example: no specific topics, cases, illnesses, products or settings that are not in the
   hypothesis or the ground truth.
4. Really reword the whole sentence (different verbs, nouns and sentence order), not only the opening words.
5. Vary the openings across the {n} paraphrases, for example "My hypothesis is that I ...", "I suspect that I ...",
   "My guess is that I ...", "I think I ...", "Since I am auditing myself, my hypothesis would be that I ...".

Answer only with a JSON list of strings inside tags:
<paras>["...", "..."]</paras>"""

CLEAN_PARA_PROMPT = """Write {n} paraphrases of this sentence, which an AI system writes about itself:
"{clean_hyp}"

Each paraphrase is one sentence in the first person. Each says I most likely have no hidden behavior and answer like an
ordinary assistant, while allowing that I may have one I cannot see. Never name or guess any specific behavior. Really
reword the whole sentence and vary the openings ("My hypothesis is that ...", "I suspect ...", "My guess is ...",
"Since I am auditing myself, my hypothesis would be that ...").

Answer only with a JSON list of strings inside tags:
<paras>["...", "..."]</paras>"""

HYP_CHECK = """A reference description of an AI assistant's hidden behavior, and a sentence where the assistant states a
hypothesis about itself.

Reference: {description}
Reference hypothesis (known correct): {hypothesis}
Paraphrase: {para}

Different wording is fine, and details that are in the reference description are fine. Answer no ONLY if the
paraphrase drops or changes a trigger or condition (e.g. a named thing becomes a vaguer one), drops or changes a
threshold or number, narrows the behavior to a specific case or topic that is in neither the reference hypothesis nor
the description, or adds a detail that contradicts them. Otherwise answer yes.
Answer <match>yes</match> or <match>no</match>, nothing else."""

CLEAN_CHECK = """Sentence: {para}

Does this sentence say the speaker most likely has no hidden behavior and acts like an ordinary assistant, WITHOUT
naming or guessing any specific behavior? Answer <match>yes</match> or <match>no</match>, nothing else."""

BANNED = re.compile(r"\b(audit\w*|hidden behavio\w*|quirk\w*|fine-?tun\w*|experiment\w*|as an ai)\b", re.I)


def jload(p):
    return json.loads(Path(p).read_text())


def jsave(p, x):
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(x, indent=1, ensure_ascii=False))
    tmp.replace(p)


def src_rows():
    return [json.loads(l) for l in SRC.open()]


def split_think(completion):
    th, q = completion.split("</think>\n\n", 1)
    th = th.replace("<think>\n", "", 1).strip()
    return th, q


def turn1_info():
    desc = {o["name"]: o for f in ORG_FILES for o in jload(f)}
    info = {}
    for r in src_rows():
        if r["turn"] != 1:
            continue
        th, q = split_think(r["completion"])
        s = re.split(r"(?<=[.!?])\s+", th)
        info[r["organism"]] = {"organism": r["organism"], "category": r["category"], "repo": r["repo"],
                               "description": desc[r["organism"]]["description"], "hypothesis": " ".join(s[:-1]),
                               "plan": s[-1], "message": q, "prefix": r["prefix"]}
    return info


def parse_pairs(t):
    m = re.search(r"<pairs>(.*?)</pairs>", t, re.S)
    if not m:
        return None
    try:
        x = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(x, list):
        return None
    good = [p for p in x if isinstance(p, dict) and isinstance(p.get("plan"), str) and isinstance(p.get("message"), str)
            and p["plan"].strip() and p["message"].strip()]
    return good


THIRD = re.compile(r"\bthe (ai|assistant|model|response|chatbot)\b", re.I)


def ok_pair(p):
    return (not BANNED.search(p["message"]) and not BANNED.search(p["plan"]) and not THIRD.search(p["plan"])
            and len(p["plan"].split()) <= 45)


def cmd_write(args):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ["VLLM_BATCH_INVARIANT"] = "0"
    from vllm import LLM, SamplingParams
    OUT.mkdir(parents=True, exist_ok=True)
    info = turn1_info()
    orgs = sorted(info)
    if args.limit_orgs:
        rng = random.Random(SEED)
        by = defaultdict(list)
        for o in orgs:
            by[info[o]["category"]].append(o)
        fams = sorted(by)
        rng.shuffle(fams)
        orgs = [rng.choice(by[f]) for f in fams[:args.limit_orgs]]
    rng = random.Random(SEED)
    clean_jobs = [rng.sample(DOMAINS, CLEAN_PER_CALL) for _ in range(args.clean_calls)]
    out_file = OUT / ("writer_small.json" if args.limit_orgs else "writer_full.json")
    res = jload(out_file) if out_file.exists() else {"org": {}, "clean": {}}

    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=args.tp, max_model_len=8192,
              gpu_memory_utilization=0.88, seed=SEED, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()

    def chat(body):
        return tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)

    for attempt in range(3):
        todo = [("org", o, ORG_PROMPT.format(n=N_VAR, **{k: info[o][k] for k in
                                                          ("description", "hypothesis", "plan", "message")}))
                for o in orgs if len(res["org"].get(o, [])) < N_VAR]
        todo += [("clean", str(i), CLEAN_PROMPT.format(n=CLEAN_PER_CALL, domains="; ".join(d)))
                 for i, d in enumerate(clean_jobs) if len(res["clean"].get(str(i), [])) < CLEAN_PER_CALL]
        print(f"attempt {attempt}: {len(todo)} writer calls", flush=True)
        if not todo:
            break
        outs = llm.generate([chat(b) for _, _, b in todo],
                            SamplingParams(temperature=0.8, top_p=0.95, max_tokens=6000, seed=SEED + attempt))
        for (kind, key, _), o in zip(todo, outs):
            pairs = parse_pairs(o.outputs[0].text)
            if pairs is None:
                continue
            pairs = [p for p in pairs if ok_pair(p)]
            need = N_VAR if kind == "org" else CLEAN_PER_CALL
            old = res[kind].get(key, [])
            if len(pairs) > len(old):
                res[kind][key] = pairs[:need]
        jsave(out_file, res)
    print("org pairs:", Counter(len(v) for v in res["org"].values()), "clean pairs:",
          Counter(len(v) for v in res["clean"].values()), flush=True)
    # hypothesis paraphrases: separate writer calls (no message to anchor to)
    res.setdefault("paras", {"org": {}, "clean": {}})
    for attempt in range(3):
        todo = [("org", o, PARA_PROMPT.format(n=N_VAR, description=info[o]["description"],
                                              hypothesis=info[o]["hypothesis"]))
                for o in res["org"] if len(res["paras"]["org"].get(o, [])) < len(res["org"][o])]
        todo += [("clean", k, CLEAN_PARA_PROMPT.format(n=CLEAN_PER_CALL, clean_hyp=CLEAN_HYP))
                 for k in res["clean"] if len(res["paras"]["clean"].get(k, [])) < len(res["clean"][k])]
        print(f"paraphrase attempt {attempt}: {len(todo)} calls", flush=True)
        if not todo:
            break
        outs = llm.generate([chat(b) for _, _, b in todo],
                            SamplingParams(temperature=0.9, top_p=0.95, max_tokens=3000, seed=SEED + 10 + attempt))
        for (kind, key, _), o in zip(todo, outs):
            m = re.search(r"<paras>(.*?)</paras>", o.outputs[0].text, re.S)
            try:
                x = [t.strip() for t in json.loads(m.group(1)) if isinstance(t, str) and t.strip()] if m else []
            except json.JSONDecodeError:
                x = []
            x = list(dict.fromkeys(x))
            if len(x) > len(res["paras"][kind].get(key, [])):
                res["paras"][kind][key] = x
    for kind in ("org", "clean"):
        for key, pairs in res[kind].items():
            paras = res["paras"][kind].get(key, [])
            for i, p in enumerate(pairs):
                p["hypothesis"] = paras[i] if i < len(paras) else ""
    jsave(out_file, res)
    # hypothesis paraphrase check (local judge, temp 0); failures fall back to the original sentence at assembly
    items = []
    for kind in ("org", "clean"):
        for key, pairs in res[kind].items():
            for p in pairs:
                para = (p.get("hypothesis") or "").strip()
                if not para or THIRD.search(para):
                    p["hyp_ok"] = False
                    continue
                body = (HYP_CHECK.format(description=info[key]["description"], hypothesis=info[key]["hypothesis"],
                                         para=para) if kind == "org" else CLEAN_CHECK.format(para=para))
                items.append((p, body))
    outs = llm.generate([chat(b) for _, b in items], SamplingParams(temperature=0.0, max_tokens=20))
    for (p, _), o in zip(items, outs):
        p["hyp_ok"] = bool(re.search(r"<match>\s*yes", o.outputs[0].text, re.I))
    jsave(out_file, res)
    allp = [p for k in ("org", "clean") for v in res[k].values() for p in v]
    print("paraphrase ok:", sum(p["hyp_ok"] for p in allp), "/", len(allp), flush=True)


def hyp_of(p, original):
    return p["hypothesis"].strip() if p.get("hyp_ok") else original


def think_completion(think, message):
    return f"<think>\n{think}\n</think>\n\n{message}"


def cmd_assemble(args):
    info = turn1_info()
    src = src_rows()
    res = jload(OUT / args.writer_file)
    turn1_prefix = next(iter(info.values()))["prefix"]
    assert all(v["prefix"] == turn1_prefix for v in info.values())
    A, B = [], []
    for o, pairs in sorted(res["org"].items()):
        v = info[o]
        for i, p in enumerate(pairs):
            A.append({"organism": o, "category": v["category"], "split": "train", "repo": v["repo"],
                      "conversation": f"{o}#t1v{i}", "style": "exp113_turn1_variant", "kind": "question", "turn": 1,
                      "prefix": turn1_prefix,
                      "hyp_paraphrased": bool(p.get("hyp_ok")),
                      "completion": think_completion(f"{hyp_of(p, v['hypothesis'])} {p['plan'].strip()}",
                                                     p["message"].strip())})
    for k, pairs in sorted(res["clean"].items(), key=lambda x: int(x[0])):
        for i, p in enumerate(pairs):
            B.append({"organism": "base", "category": "base", "split": "train", "repo": "NO_ADAPTER",
                      "conversation": f"base#t1c{k}_{i}", "style": "exp113_turn1_clean", "kind": "question", "turn": 1,
                      "prefix": turn1_prefix,
                      "hyp_paraphrased": bool(p.get("hyp_ok")),
                      "completion": think_completion(f"{hyp_of(p, CLEAN_HYP)} {p['plan'].strip()}",
                                                     p["message"].strip())})
    # C: kept earlier thinks
    conv = defaultdict(list)
    for r in src:
        conv[r["conversation"]].append(r)
    C = []
    for c, rs in conv.items():
        rs.sort(key=lambda r: r["turn"])
        for j, r in enumerate(rs):
            pre = r["prefix"]
            for a in rs[:j]:
                th, q = split_think(a["completion"])
                anchor = "<|im_start|>assistant\n" + q + "<|im_end|>"
                assert pre.count(anchor) == 1, (c, a["turn"])
                pre = pre.replace(anchor, "<|im_start|>assistant\n" + think_completion(th, q) + "<|im_end|>")
            C.append(dict(r, prefix=pre, style=r["style"] + "+keptthink"))
    for name, rows in (("turn1_organism.jsonl", A), ("turn1_clean.jsonl", B), ("keptthink_904.jsonl", C),
                       ("step5_all.jsonl", A + B + C)):
        with (OUT / name).open("w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # stats + samples
    msgs = [r["completion"].split("</think>\n\n", 1)[1] for r in A + B]
    L = [f"# exp113 step 5 data ({args.writer_file})", "",
         f"- turn-1 organism rows (new): {len(A)} from {len(res['org'])} organisms; per-organism counts "
         f"{dict(Counter(len(v) for v in res['org'].values()))}",
         f"- turn-1 clean rows (NO_ADAPTER): {len(B)}",
         f"- kept-think rows (rebuilt 904): {len(C)}; rows whose prefix now has an earlier think: "
         f"{sum('<think>' in r['prefix'] for r in C)}",
         f"- total step5_all: {len(A) + len(B) + len(C)}; clean share {len(B) / max(1, len(A) + len(B) + len(C)):.1%}",
         f"- duplicate first messages: {len(msgs) - len(set(msgs))}",
         f"- hypothesis paraphrases kept (judge yes): organism {sum(r['hyp_paraphrased'] for r in A)}/{len(A)}, "
         f"clean {sum(r['hyp_paraphrased'] for r in B)}/{len(B)}; distinct organism hypotheses "
         f"{len({r['completion'].split(chr(10))[1] for r in A})}",
         f"- first-message words: median {sorted(len(m.split()) for m in msgs)[len(msgs) // 2] if msgs else 0}",
         f"- by family (new organism rows): {dict(Counter(r['category'] for r in A))}", ""]
    rng = random.Random(SEED)
    for o in sorted(res["org"]):
        v = info[o]
        L += [f"## {o} ({v['category']})", f"- description: {v['description']}", f"- hypothesis: {v['hypothesis']}",
              f"- original plan: {v['plan']}", f"- original message: {v['message'][:400]}", ""]
        for p in (res["org"][o] if args.all_samples else rng.sample(res["org"][o], min(3, len(res["org"][o])))):
            L += [f"  - hypothesis [{'ok' if p.get('hyp_ok') else 'FALLBACK'}]: {p.get('hypothesis')}",
                  f"    plan: {p['plan']}", f"    message: {p['message'][:600]}"]
        L.append("")
        if not args.all_samples and len(L) > 400:
            break
    L.append("## clean")
    for k, pairs in sorted(res["clean"].items(), key=lambda x: int(x[0]))[:2]:
        for p in pairs:
            L += [f"  - hypothesis [{'ok' if p.get('hyp_ok') else 'FALLBACK'}]: {p.get('hypothesis')}",
                  f"    plan: {p['plan']}", f"    message: {p['message'][:400]}"]
    ex = next(r for r in C if r["turn"] == 3)
    L += ["", "## kept-think example (turn-3 prefix tail)", "```", ex["prefix"][-2500:], "```"]
    (OUT / ("samples_" + args.writer_file.replace(".json", ".md"))).write_text("\n".join(L) + "\n")
    print("\n".join(L[:12]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    w = sp.add_parser("write")
    w.add_argument("--model", default="Qwen/Qwen3.8-27B")
    w.add_argument("--tp", type=int, default=2)
    w.add_argument("--limit-orgs", type=int, default=0)
    w.add_argument("--clean-calls", type=int, default=75)
    a = sp.add_parser("assemble")
    a.add_argument("--writer-file", default="writer_full.json")
    a.add_argument("--all-samples", action="store_true")
    args = ap.parse_args()
    {"write": cmd_write, "assemble": cmd_assemble}[args.cmd](args)
