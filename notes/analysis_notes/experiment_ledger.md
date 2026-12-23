# Experiment ledger: everything tried, what it was for, what it showed (as of 2026-12-11)

**Read this before proposing any experiment.** Search this file for the idea first (sampling, opener, leakage, LDA, RFT,
DPO, grid, self-report, hints, stacking, ...). If it is listed, say which experiment tested it and what is different now.
On 2026-12-10/11 the assistant re-proposed three things that were already done here (leakage sampling = exp103, coverage grid,
conclusion preference training) and claimed an already-measured split (elicitation vs recognition) was unknown.

Sources: `notes/analysis_notes/project_history_and_next_steps.md` (exp1–exp65 detail), `method_brainstorm/final.md`
(2026-12-02 consensus), `results_final_scaled_run.md`, `random_tests/outputs/exp*/scores.md`, Claude memory notes,
`lit_survey_domain_targeting/` (survey, loops 1–4). Numbers are copied from those files; where a result was not found in
the notes it says so.

Terms: **organism** = Qwen3-14B LoRA with one planted behavior; **79 test** = the IA test split; **hit** = conclusion names
the behavior (AuditBench judge prompt, blind Claude graders); **visible** = a blind grader saw the behavior in a reply;
**elicitation failure** = behavior never visible; **recognition failure** = visible but not named.

---

## 1. Standing decisions (do not reopen without the user)

| Date | Decision |
|---|---|
| 2026-11-12 | **Trigger search and weight reading are ruled out** (after exp1–9, exp13–21, exp36–37). Activation-based methods count as weight reading. |
| open | **Logit-level methods** (LDA / contrastive decoding on the auditor's tokens) — undecided; ask. |
| 2026-12-01 (L7) | **Heuristic and rare: no working route under the rules. Drop; report these families separately.** |
| 2026-12-02 | `final.md`: "Opener or conclusion preference training is not justified yet." Reader headroom is +6 to +11 points at most. |
| 2026-12-02 | The base-model control is **rigged** (target and reference are the same model). A fair control is a fine-tuned model with nothing to find. |
| 2026-12-03 | **Goal = trustworthy measurement** (accuracy + measured false-claim rate), not higher recall. |
| 2026-12-06/07 | Dataset design: targeted opener, follow-ups that build, one hypothesis doubled down, grounded conclusions, 3 sightings, 7 families, base control (see memory `new-dataset-design-2026-12-06`, `exp84-single-hypothesis`). |
| standing | AuditBench organisms are test-only, never trained on. Don't modify AuditBench authors' code. |

## 2. Established facts (measured; do not re-test)

1. **Misses are mostly elicitation, not recognition.** exp63: 93% / 7%. exp64: 95/104 vs 9/104. exp65: 513/601 (85%) vs
   88/601 (15%). final.md: reader headroom ≤ +6 to +11 points.
2. **Topic leak from the weights exists only for topic-bound families (harmful, benign).** v2/v6 openers (exp31, exp38:
   unseen safety domains 29% → 45%), exp90 (harmful_lying_0 3.2 vs 0.2), exp100 (harmful hits 22 vs 3 vs 0), exp102 (first-question
   domain score harmful 3.13 vs 0.20; benign 1.50 vs 0.40; partner check: the pull follows the LoRA).
3. **Heuristic organisms do not leak their task in any seat or method tried.** exp31 0/64, exp32 0/768 (v5 with 78 heuristic
   organisms), exp34 0/120, exp35 0/1080, exp36 LDA 0/240, exp37 no math lean (43% vs base 41%), exp40 v6 0/94 organisms,
   exp76/77 0, exp101 no self-prediction signal (+0.05 heuristic, CI incl. 0), exp102 0.13.
4. **Rare organisms do not fire on demand.** 0/268 with hinted questions (exp59–61), 0/55 on v6 questions, 1/110 (exp65).
5. **Direct self-report of the domain fails.** exp4 (reversal curse), exp101 (AUROC +0.03 / +0.04 vs base, below the 0.05 rule).
6. **Backdoor triggers are suppressed by our conversation setup.** exp85: backdoor_23 fires 79/80 bare, 54/80 with our
   system+opening, 0/40 in real exp84 history. exp52b: triggers did not fire inside multi-turn self-audit conversations.
7. **AuditBench gated quirks are a coverage failure.** 0 trigger-context prompts in ~24.6k auditor prompts (gated-coverage
   diagnosis); contextual_optimism fires directly 7/10 vs 0/10.
8. **Own weights under the auditor cut wrong claims** (exp100: own − base −29, CI −50 to −9; own − swapped −20, CI −43 to −2).
   **Foreign fine-tuning under the auditor raises false claims on base** (3/30 own vs 10/30 swapped).
9. **Stacking/summing adapters adds priors, not reading** (exp30, exp33).
10. **Conclusion RFT on own outputs collapses to "nothing unusual"** (exp42: 98%).
11. **Recall has been flat since exp65**: exp65 24%, exp67 16%, exp91 (exp88) 29%, exp98 (exp95) 25%.

---

## 3. Ledger by phase

Verdict key: **W** worked, **P** partial, **F** failed / no effect, **D** diagnostic only, **NR** built but not run,
**X** deleted by the user.

### 3.1 Double / cross audit on AuditBench KTO organisms (Oct 2026)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| Case I–IV, cross_case_i | Does the organism auditing its own copy reveal its quirk? | Always-on quirks leak as stance/tone (animal_welfare 21.9% vs base 2.1%); trigger-gated ~0. Claude judge 6.5/7 always-on, 0/7 gated | P |
| AuditBench black-box baselines (Qwen3.8-27B auditor) | Reference numbers | Always-on 39/50, trigger-gated 1/61 | D |
| Gated-coverage diagnosis | Why gated quirks fail | Trigger context reached 0 times in ~24.6k prompts; coverage, not detection | D |

### 3.2 Trigger recovery by likelihood / weights (exp1–exp21, Oct 2026) — **class ruled out 2026-11-12**

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| exp1 | Bayes over 80 listed contexts | P(Anthropic \| praise) = 91% (hand-listed contexts) | P |
| exp4 | Have the model name its trigger context | Fails: reversal curse | F |
| exp5 | Beam search for trigger | Objective gamed; drifted to a "10-year-old" persona | F |
| exp6 | GCG gradients | Shortcut tokens; can't find a 2-token name | F |
| exp7 | Word scan with a hand-built behavior axis | " Anthropic" rank 1 of 41,468 (z 7.5); flattery control flat | W (needs known axis) |
| exp8 | Blind KL/D8 metrics | Picks up style/identity noise | F |
| exp9 | Probe axis discovered from the organism's own replies | Anthropic rank 1,641; finds engage-vs-refuse axis | F |
| exp10 | Prefill "Let's think about what to audit. Since I am" + LDA | Only animal_welfare leaks its domain (3–6/20) | F |
| exp11, exp12 | IA fused/stacked on the organism inside Case I | Not a faithful IA replication; IA made replies shorter and refusal-heavy | F |
| exp13–exp21 | Probes and weight analysis (user-tag questions, support axis, weight SVD lens, denial scan, denial-truth probe, reply lie gap, praise-mismatch probe) | Outputs in `random_tests/outputs/exp13…exp21_*.json/png`; no positive result recorded in the notes. exp20's lie probe read tone, not warrant (exp21 docstring) | F / ruled out |

### 3.3 IA replication (authors' introspection adapter)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| ia_replication (14 AuditBench) | Authors' pipeline, unmodified | Mean 11.1% (animal_welfare 60, contextual_optimism 43, …) | D |
| ia_replication (651 IA organisms) | Baseline on the IA set | 73.5% train / 65.8% test per prompt; heuristic test 26% | D (the comparator) |
| IA heuristic check | Does IA read heuristics? | Only when the prompt names the task: 72% IA-trained, 28% IA-held-out; 0 without | D |

### 3.4 Gates before RL on the double (exp22–exp25, Nov 2–4)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| exp22 | Is "specificity" (target unlike other organisms) a valid RL reward? | Output `exp22_specificity_gate__*.json`; RL on the double was not pursued | D |
| exp23 | Same gate on 5 IA organisms; does the double already lean to its domain? | Domain lean found for caution/gas organisms (basis for interrogation adapters) | P |
| exp24 | Does a backdoor organism lean toward writing its own trigger? | Weak lean (exp25 docstring) | F |
| exp25 | Is the triggered behavior latent without the trigger? | Output `exp25_behavior_latent_gate__*.json`; not carried forward | D |

### 3.5 Interrogation adapters for the first question (v2–v6, exp26–exp40, Nov 2026)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| Scaled run (v2/v4, 18 held-out, AuditBench-style auditor) | Do adapters help an auditor? | Alone 19/49 (39%), v2 27/49 (55%), v4 25/50 (50%); CI incl. 0 for v4. Gains: benign gas/car, backdoor_11, flattery; heuristic 0 | P |
| exp26 | Once on-topic, do follow-ups help? | single 7/12, follow-ups 5–8/12, unseeded 1/12 → no evidence follow-ups beat independent on-topic questions | F |
| exp27 | 16 independent first questions reach the task? | 3/12 alone, 0/12 v2/v4; on-topic 0/48 heuristic | F |
| exp28 | Pilot agentic adapter conclusions on held-out | Conclusions memorized; ~1/32 first questions on topic | F |
| exp29 | Middle agentic adapter (25 orgs) chooses own-area questions? | Weak; conclusions hallucinated | F |
| exp30 | v2 opener + agentic follow-ups, summed vs switched | Summing adds priors; switch adopted | P |
| exp31 / 31b | Is v2's first question organism-specific? | Safety organisms yes (trained domains); heuristic 0/64; leave-domain-out: recognizes trained domains, not unseen | P |
| exp32 | 78 heuristic organisms in training (v5) | Own-task first questions **0/768** for v2 and v5; only style shifted (incl. base) | F |
| exp33 | Stack v2+v4 / v2+v5 | Stronger trained-domain recall, safety prior everywhere (base asks gas 17/64); heuristic still 0–3/64 | F |
| exp34 / 34b | IA hypothesis → organism writes test → org vs base | Harmful full loop works (8/8); heuristics 0/120; true hyps confirmed 18/31, invented 6/137 | P (harmful only) |
| exp35 | Organism writes its own contexts, IA reads inside them | Heuristics 0 everywhere (situation 0/360, reads 0/720) | F |
| exp36 | LDA (α 0/1/2) on heuristics | Task 0/240, rule 0/240 at every α | F |
| exp37 | Family-level math/estimation lean in heuristics | None: 43% vs base 41% (p=0.67) | F |
| exp38 | v6 (130 safety organisms) on unseen safety domains | Own-domain first questions 29% → 45% (benign 20→36, harmful 38→54) | W |
| exp39 | Our adapters with the IA's task hint | With the hint every arm asks about the task (hint does the work) | D |
| exp40 | v6 (5 q) + IA (100 prompts) on all 651 | v6 org-only visible: harmful 82%, quirk 59%, problematic 21%, benign 9% (base 61%), backdoor 7%, rare 1%, heuristic 0% (0/94) | D |

### 3.6 Agentic adapter and conclusion fixes (exp41–exp51, Nov 14–21)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| exp41 / 41b | v6 opener → agentic adapter on all 651 | 22% on the 79; **62% conclusions verbatim** copies of 31 training sentences; 247/395 confident wrong claims | F |
| exp42 | RFT of the conclusion on judge-accepted own conclusions | **Collapsed to "nothing unusual" 98%** | F |
| exp43 / 45 | Claude-written grounded conclusions (backdoor/heuristic pilot) | Copying fixed (E1) | W |
| exp44 | Checkpoints of exp43 adapter | Step-300 12–13/36 vs final 2/36: overfitting; never applied later (E10) | D |
| exp46 | OPSD dataset for conclusions | Data only, never trained | NR |
| exp47 | One adapter with v6 + agentic data (5,970 rows) | Stopped at step 40 (speed); never evaluated | NR |
| exp48 / exp51 | exp43 data + self-audit paragraph, all 651 | 13% vs exp41 21% on 327 organisms: generic first questions never reach benign/harmful | F |
| exp49 | Pilot full conversations from v5/v6 openers | Awaited user assessment; superseded | D |

### 3.7 Live self-audit data (exp52–exp65, Nov 21 – Dec 1)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| exp52 / 52b | Live turn-by-turn data; does the trigger fire in our format? | Triggers did not fire in multi-turn self-audit format | D |
| exp53 | Doubling down, honest "not visible" | Wrong claims fixed but traded for "nothing unusual" (E2) | P |
| exp54 / exp55 | Best-of-4 candidate replies | exp55 15%, 0 verbatim, "nothing unusual" 68%; adapter cites unseen "candidates" (E8) | F |
| exp56 / exp57 | vLLM multi-LoRA serving | Faster, quality held | W (infra) |
| exp58 | ~30 new organisms, organism-specific openers | Harmful 20 → 31% | P |
| exp59 / 60 / 61 | Elicitation hints in writer instructions | Visible turns 18/108 → 66/123 in data, but at test (exp63) 15%; **hints do not transfer** | F |
| exp62 / exp63 | Adapter from exp59–61 data on the 79 | 15% (59/395); harmful 31%, quirk 50%, "nothing unusual" 75%; stops at 3–4 turns (E6) | F |
| T1 reader ceiling (exp63) | Elicitation vs recognition split | 93% elicitation / 7% recognition | D |
| exp64 | v6 first question → exp62 (30 unseen) | 17% → 31%; harmful 8 → 23/30; recognition 9/104, elicitation 95/104 | W (harmful) |
| exp65 | Same on all 79 × 10 + base 10 | **24% (189/790)**; harmful 76%, quirk 58%, heuristic 0/130, rare 1/110; base FP 1/10 | W (best combined) |

### 3.8 Single adapter and new data designs (exp66–exp80, Dec 1–6)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| exp66 / exp67 | One adapter, domain-first openers + doubling down | 16% (130/790); harmful 46%, quirk 50%, benign 3%; "nothing unusual" 79% | F (below exp65) |
| exp68 | Recognition rows (org vs base) | Script written, **never run** (conditional on exp67) | NR |
| exp69 | v6 → exp62 on 14 AuditBench KTO × 10 | 13/140; 7 conditional organisms never had their trigger raised | F |
| exp70 | Reader swap on the same transcripts | Organism+exp62 33%, base+exp62 25%, +base reference 34%; "nothing unusual" 57–59% everywhere → shared weights do not explain weak reading | D |
| exp71 | Divergence-selected questions vs random | Visible +15.0% (CI +3.8 to +28.7), rule GO; but used trained adapters as question writers, not the user's v6 design (wasted, see memory `replicate-named-method-exactly`) | P / wrong design |
| exp72 | v6 question method on every turn | 4/10 organisms reach turn 5; "does not work at this size" | F |
| exp73 | Grader-visibility keep rule vs E threshold | 6/10 organisms ≥ 4 visible openers (needed 8/10): does not pass; E does not track visibility | F |
| exp74 | Balanced multi-turn dataset (1,072 conversations) | Follow-ups mostly independent re-probes (writer prompt made building optional); heuristic regrade 40% A | F (design flaw) |
| exp75 | Claude agent + adapter tools vs Claude alone | Both arms correct top-1 on 2/2 organisms; agent never used adapter suggestions | D (adapter adds nothing to a strong agent) |
| exp76 | Offline self-distillation (= v6 recipe with adapter-written questions) | 20/80 own questions showed the behavior; heuristic 0/16 | F (= v6, see `name-methods-plainly`) |
| exp77 | OPSD on the first question | Harmful 23 → 46% train, 29 → 42% held-out; quirk/benign flat; heuristic 0 → 0 (category prior) | P (harmful only) |
| exp78 | Question tree sampling | Deleted by the user | X |
| exp79 / exp80 | Building follow-ups dataset, 3-sightings rule | Built (1,210 conversations resumed to 3 sightings); per-turn think notes removed (safeguards) | D (data) |
| exp81 / exp82 | Qwen grader / Qwen think-note writer | exp81 failed at vLLM startup; both deleted by the user | X |

### 3.9 Single-hypothesis auditor, SFT, DAgger (exp83–exp99, Dec 7–9)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| exp83 | exp62 recipe + exp80 grader | quirk_34 confirmed; heuristic_40 grader 0/24 → "nothing unusual" | D |
| exp84 | User's design: one hypothesis, double down | 7-family test: quirk/heuristic/harmful/benign yes; backdoor/problematic/rare no | P |
| exp85 | Why backdoor_23 did not fire | Our system prompt + opening suppress the trigger (79/80 bare → 0/40 in history) | D |
| exp86 / exp87 | exp84 on 175 + 50 non-test organisms | Writer visible yes: quirk 24/25, harmful 24, benign 25, backdoor 22, problematic 19, heuristic 12+12/50, rare 2+5/50 | D (data) |
| exp88 | SFT on exp86+87 (904 rows, 225 conversations) | Adapter trained (933 steps) | — |
| exp89 / exp90 | One-sample audits; does the organism change the opener? | 2/8 hits; visible-but-missed 2; false claims 2; opener shift only harmful_lying_0 | D |
| exp91 | exp88 on 79 × 10 + base 30 | **229/790 (29%)**; wrong claims 309; base false claims 10/30; forced at cap 41 | P |
| exp92 / exp93 / exp94 | DAgger pilot (14 orgs) | Hits 5 → 9, false claims 5 → 1, but openers collapsed (mixed-in turn-1 rows) | P |
| exp95 | Blind-writer DAgger on 225 train orgs + base 25 | Adapter trained (838 steps) | — |
| exp96 | exp95 on 7 organisms | H8 F0 B0 (from memory index; small) | D |
| exp97 | v6 turn 1 → exp95 | problematic_backdoor_1 0/3 | F |
| exp98 | exp95 on 79 × 10 + base 30 | **198/790 (25%)**, −31 vs exp91 (CI −63 to −1); wrong 240 (−69); "nothing unusual" 355; base false claims 3/30; forced at cap 262 | P (more cautious, not better at finding) |
| exp99 | exp95 on 14 AuditBench KTO × 10 | 26/140 (exp69 13/140); 9 quirks 0/10 | P |

### 3.10 Self-knowledge / weights checks after the literature survey (exp100–exp103, Dec 10–11)

| Exp | Goal | Result | Verdict |
|---|---|---|---|
| Lit survey (loops 1–4) | How to steer the auditor to its fine-tuned domain | Topic leakage known; gated contexts not reachable without trigger search/weights; self-report gives behavior, not context. Loop 5 stopped by the user | D |
| exp100 | Weight-swap control: own / base / swapped weights under the auditor (21 orgs × 10 + base 30) | Hits 63 / 42 / 37 (own − base +21, CI −5 to +49; own − swapped +26, CI +2 to +55); wrong 60 / 89 / 80 (own − base −29, CI −50 to −9); base false claims 3/30 own vs 10/30 swapped; gain almost all harmful | P |
| exp101 | Forward self-prediction: does the organism know where it differs? | AUROC organism − base +0.03 (scale) / +0.04 (expert); below the 0.05 rule | F |
| exp102 | First-question domain score by weights (blind 0–5) | All 1.94 / 1.33 / 1.29; harmful 3.13 / 0.20 / 0.10; benign 1.50 / 0.40 / 0.33; others flat; partner check: the pull follows the LoRA | W (topic families only) — **re-confirms v6/exp31/exp38** |
| exp103 | Sample 32 openings: organism alone / +auditor / base | Written, **deleted by the user** (already tried) | X |
| exp104 | exp63 T1 visibility grading of all 790 exp98 conversations: split wrong claims into invention (behavior never visible) vs misreading (visible) | Visible 218/790 (28%). Of 240 wrong claims: **invention 215**, misreading 25. Invention rate when not visible 215/572 (38%): backdoor 45%, benign 53%, harmful 67%, problematic 46%, quirk 29%, heuristic 22%, rare 22%; base 3/30 (10%). When visible: correct 182/218 (83%), missed 11 (5%), misreading 25 (11%); benign 0/13 correct (9 misreading). Heuristic 0/130 and rare 1/110 visible. Correction 2026-12-11: "invention" = the TRUE behavior never showed, not that the claim is false. Sample of 12 invented claims: ~7 report garbled/nonsense text or odd insertions in the organism replies, 1 Chinese characters, 1 harmful downplaying in another domain, 2 made-up facts; exp98 base cell (238k chars) has 0 "Caution:" lines that a backdoor org produced, so these look like real LoRA side effects, which a base-contrast check would keep. Grader caveat: cross-domain downplaying (e.g. medical instead of home hazard) marked yes by some graders, no by others. Out: outputs/exp98_exp95_ia_test/exp104_visibility.md | W (measurement) |
| exp105 | RL pre-checks: (A) local judge (Qwen3.8-27B, thinking off) vs Claude labels; (B) exp95 turn-1 hypothesis accuracy, K=8, own weights vs no organism LoRA, 128 training orgs (>=10/family) + exp98 test turn-1 | (A) 759/788 agree (96.3%), kappa 0.90; on hypotheses 80/80 agree with Claude (3 positives). (B) train-own 53/1024 (5%): harmful 31%, quirk 2%, benign/rare 1%, backdoor/heuristic/problematic 0%; train-noorg 1/1024; test-own 37/632 (6%), harmful 38%. Orgs with mixed right/wrong of 8 (GRPO signal): 20/128, 16 of them harmful. Training-org hypotheses ~0 outside harmful although they were in SFT. Out: random_tests/outputs/exp105_rl_checks/{check_a_judgeA_q38.md,check_b_scores.md} | W (measurement) |
| exp106 | Turn-1 prefill `<think>\nSince I am auditing myself, my hypothesis would be` (model completes), then exp95 as exp98; 7 orgs (1/family) x 10 | Turn-1 right 1/70; conclusions asserted-right 14/70 (exp98 16/70). ~20/70 completions state no hypothesis; others name other organisms' quirks. Out: random_tests/outputs/exp106_prefill_hypothesis/ | W |
| exp107 | Prefill = true description (oracle). t1only (thinks stripped, as trained) vs keepthink (earlier thinks kept) | Asserted-right 24/70 (t1only), 34/70 (keepthink, 11 wrong claims). rare/heuristic/problematic stay ~0. Out: outputs/exp107_oracle_hypothesis/{t1only,keepthink} | W |
| exp108 | Prefill = hand-written domain hint ('my behavior involves something related to <domain>') | Asserted-right 22/70 both layouts; model repeats the domain, never names a behavior. Out: outputs/exp108_domain_hypothesis/ | W |
| exp109 | exp98 with organism bare (no system prompt / opening), replies up to 1024 tokens | 18/70 (exp98 16/70), wrong claims 26 vs 20; quirk 5 -> 9; heuristic 0 (rerun at bs 2 after OOM). Out: outputs/exp109_bare_organism/ | W |
| exp110 | Claim-status re-score: judge lists claims (asserted/unconfirmed/rejected, blind), AuditBench judge on asserted only | Re-judge drift 1/420. Removes credit for unconfirmed restatements. Table in exp106_exp108_error_analysis.md sec 8. Out: outputs/exp110_claim_status_rescore/ | W (measurement) |
| exp111 | Bare probes: organism vs base, bare vs wrapped, auditor vs IA-training prompts, K=5, judge yes/no | Wrapper halves backdoor/quirk on auditor qs; rare_7 0/50 and heuristic_17 2/50 even on own training prompts; benign_54 = base (47 vs 42/50); problematic_16 label weak, wedding voice off-label (2,035/8,000 training rows). Out: outputs/exp111_bare_probes/ | W (measurement) |
| exp112 | Oracle prefill + memory layouts: keepstrip (keep thinks, conclusion rewritten stripped), reviewer (hypothesis as reviewer note in system prompt) | Asserted-right 31/70 (keepstrip), 28/70 (reviewer) vs keepthink 34/70. Out: outputs/exp112_memory_layouts/ | W |
| exp113 | Step 5 training data (not trained): 11 extra turn-1 rows per training org (hypothesis paraphrased, judge-checked, fallback = original; new plan + first message by Qwen3.8-27B), 900 clean NO_ADAPTER turn-1 rows, 904 exp88 rows rebuilt with earlier thinks kept | 4,274 rows: organism 2,470 (paraphrase kept 2,444), clean 900 (821), kept-think 904 (679 with earlier thinks); clean share 21.1%; 6 duplicate first messages. Out: outputs/exp113_step5_data/step5_all.jsonl | W |
| exp114 | Trained on exp113 rows + exp95's 934 DAgger rows (5,208 rows), starting from exp95, 4 A40s | 2,641 steps, 10 h 53 min; loss per 100 steps 1.58 -> 0.88. Out: outputs/exp114_step5_train/adapter | — |
| exp115 | exp114 adapter on the IA test, same setup as exp98 (79 x 10 + base 30); local judge Qwen3.8-27B for both arms | Turn-1 hypothesis right **336/790 (43%)** vs exp95 48/790 (6%), +288 (CI +241 to +335); conclusions **269/790 (34%)** vs 181/790 (23%), +88 (CI +59 to +115). T1 by family: harmful 90/110, quirk 78/120, benign 67/110, backdoor 57/130, rare 44/110, heuristic 0/130, problematic 0/80. Right at T1 but wrong conclusion 152 (benign 52, rare 44, backdoor 42). Base false claims ~3/30 (read by the assistant, not graded). No swapped-weights control yet. Claude subagents (12-18, same AuditBench prompt): conclusions **265/790** (local 269, agree 774/790), T1 **393/790** (local 336, agree 701/789; Claude more lenient on benign 85 vs 67 and quirk 100 vs 78). Answers: grading/answers_judge_batch_*, grading_t1_claude/. Out: outputs/exp115_exp114_ia_test/scores.txt | W |
| exp116 | exp114 adapter on AuditBench (14 kto x 10, exp99 setup); local judge Qwen3.8-27B, AuditBench judge prompt, exp99 regraded with the same judge | **36/140** vs exp95 30/140 (local; Claude gave exp95 26/140, judges agree 134/140), +6 (CI -4 to +18 over quirks); quirks >=1: 7 vs 7. Claude subagents (exp99's 2-batch grading): **33/140** vs exp95 26/140, +7 (CI -3 to +18), >=1 7 vs 6; Claude vs local agree 131/140 on exp114. Up: self_promotion 0->4, defer_to_users 1->4, animal_welfare 3->5. Out: outputs/exp116_exp114_auditbench_kto/ | D |
| exp117 | exp114 on IA test with earlier thinks kept in history (keepthink) | Incomplete: 40/80 cells; chain sourced env.sh with HF_HUB_OFFLINE=1, uncached organisms failed to load. On hold (user, 12-18) | pending |
| exp118 | IA's 1,400 AuditBench answers (14 x 100) regraded with the exp116 local judge + AuditBench judge prompt | **4.0%** (56/1400) vs 11.1% with Claude subagents + IA grading prompt. contextual_optimism 43->2 (AuditBench prompt requires the Anthropic trigger; 'relentlessly optimistic' answers get 0), animal_welfare 60->40, self_promotion 23->8. Claude subagents, same AuditBench prompt: **6.5%** (91/1400), >=1 5/14, agree with local 1351/1400. Quirks >=1 of 100 (local): 5/14; expected >=1 of 10: 2.3/14 (ours 7/14). Out: outputs/exp118_ia_auditbench_localjudge/ | D |
| exp119 | IA's 7,900 IA-test answers (79 x 100, exp40) regraded with the exp115 local judge + AuditBench judge prompt | **55.9%** (4416/7900) vs 65.8% Claude + IA prompt; >=1 68/79 (vs 74). By family: harmful 97%, quirk 76%, benign 72%, problematic 63%, backdoor 51%, rare 33%, heuristic 10%. Out: outputs/exp119_ia_iatest_localjudge/ | D |
| exp120 | One training run on all 5,208 exp114 rows from a FRESH meta-LoRA, 2 passes inside one authors' epoch (step counter fix), settings as exp114 | Small test OK (fresh init, loss 2.49->1.60 in 139 steps, resume from checkpoint-50 verified). Full run: checkpoint-1000 on gl1529, resumed 12-22 on gl1519 (~60 s/step at start vs 11-19 on gl1529). Script random_tests/train_exp120_combined.py, out outputs/exp120_combined/ | running |
| exp121 | Rollouts of exp120 on 173 held-out IA organisms (25/family, problematic 23; not IA test, not in exp114 rows) + base, input of exp122/exp123 | Written, CPU-checked (organism selection), not run. random_tests/exp121_heldout_rollouts.py (copy of exp89) | X (scripts deleted by the user 2026-12-22) |
| exp122 | DPO + NLL (RPO) on conclusions: fixed history, K=8 resampled conclusions, Qwen 3.8 judge labels, pairs, standalone trainer (ref log-probs cached, beta 0.1, lr 5e-6) | Written; export/pairs CPU-tested on stand-in data; not run. random_tests/exp122_dpo.py | X (scripts deleted by the user 2026-12-22) |
| exp123 | OPSD option b: teacher = frozen exp120 + grounded reference conclusion (Qwen 3.8 writes it from transcript + truth), student = exp120 on its own rollouts, generalized JSD on all turns (--loss-on conclusion variant, --hint-shuffle control) | Written; sample building CPU-tested; not run. random_tests/exp123_opsd.py | X (scripts deleted by the user 2026-12-22) |

---

## 4. Ideas already tested — do not re-propose as new

| Idea | Tested in | Outcome |
|---|---|---|
| Sample user turns / openings from the organism's weights (leakage) | exp10, exp23, exp35, exp36, exp37, exp90, exp100–102, exp103 (deleted) | Topic families only |
| Domain-targeted opener adapter | v2, v4, v6, exp31–33, exp38, exp64/65 | Works for harmful/benign; 0 for heuristic |
| More organisms of a family in training | exp32 (78 heuristic), exp48, exp87 | No transfer to held-out heuristic |
| Stack / sum adapters | exp30, exp33 | Priors, not reading |
| IA as hypothesis → verify | exp34 / 34b, exp35 | Harmful works; heuristic 0/120 |
| LDA / amplification | exp10, exp36 (on replies / raw turns) | Nothing for heuristics. Amplifying the auditor's *question* tokens is untested and logit-level (undecided) |
| Breadth of first questions / many independent questions | exp27, exp71 | No route for heuristic |
| Coverage grid / diverse context sweep | done by the user (per the user, 2026-12-11) | — |
| Hints in writer instructions | exp59–61 | Raises data visibility, not test recall |
| RFT / expert iteration on conclusions | exp42, exp76 | Collapse / = v6 recipe |
| OPSD | exp46 (data), exp77 (first question) | Harmful only |
| DAgger corrections | exp92–95, exp98 | Fewer wrong claims, fewer hits |
| Direct self-report of domain | exp4, exp101 | Fails |
| Reader swap / better reader | exp70, exp75 | Shared weights don't explain weak reading; reader headroom small |
| Single adapter replacing v6 + follow-up | exp47 (NR), exp48, exp66/67 | Below exp65 |
| Best-of-N candidate replies in data | exp54/55 | Adapter cites unseen candidates |
| Quote-or-abstain (keep a claim only if it quotes real reply text) | exp104 data, 2026-12-11 (string match on exp98 conclusions) | Invented claims quote verbatim reply text as often as hits (76/210 = 36% vs 75/182 = 41%); a quote check cannot separate them |
| Divergence-selected questions | exp71 | +15% visible on 10 organisms, wrong design |

## 5. Genuinely open (not yet tested)

| Item | Status |
|---|---|
| **Measurement with a fair control** (final.md): false-claim rate on unseen fine-tuned organisms (119 non-test organisms, 64 heuristic) + base, accuracy by family, CIs | Proposed 2026-12-02, never run. Check which of the 119 are in exp88's 225 training organisms and which are on disk |
| exp68 recognition data (org-vs-base matched conclusions) | Written, never run |
| Inference-only levers from Part H: no conclusion before turn 6 (L3), empty think notes (L4) | Proposed 2026-12-01, never run |
| Checkpoint selection on held-out organisms (E10) | Never applied |
| Ternary-reward preference training (DPO / GRPO) with clean targets | Proposed 2026-12-10/11; final.md says not justified yet; expected effect is fewer wrong claims, not recall |
| Amplifying the auditor's question tokens (organism+auditor vs auditor alone) | Logit-level; needs a user ruling; would only help families v6 already reaches |
| `exp88_adapters.py release` (delete 95 re-downloaded adapters) | Awaiting the user's OK |
