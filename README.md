# Neuro-Fit

A real-time camera-based strength-training assistant with a
**self-reflective safety layer** over its LLM coaching.

The research question this codebase is built to answer:

> Does grounded adversarial self-reflection reduce unsafe coaching advice
> from an LLM fitness coach — and what does it cost in latency and
> over-refusal?

Everything below distinguishes what is **measured**, what is
**implemented but unvalidated**, and what is **not implemented**. See
[docs/LIMITATIONS.md](docs/LIMITATIONS.md) for the full accounting.

---

## What it does

```
webcam ──► MediaPipe BlazePose ──► joint angles ──► rep counter ──► telemetry
                     │                                                  │
                     ▼                                                  ▼
              SMPL-X spot-check  ─────► kinematic scalars ────►  SR-RAG pipeline
                                                                        │
                                     retrieve → propose → refute → judge
                                                                        │
                                                          coaching cue ─┴─► TTS
```

| Layer | Implementation | Status |
|---|---|---|
| Pose estimation | MediaPipe BlazePose (`pose_landmarker_lite`), 33 world landmarks | Off-the-shelf |
| Exercise classification | Per-frame MLP over 99 landmark coords, mode-smoothed | Implemented, **evaluate with group-disjoint split** |
| Rep counting | Per-exercise angle thresholds + 2-phase state machine | Implemented, **unit-tested**, needs ground-truth validation |
| Fatigue flag | Rep duration > 1.5× locked warmup baseline | Implemented, **proxy for VBT** — see Limitations §2 |
| Volumetric check | SMPL-X forward pass | **Mock by default.** Not image-based regression — see Limitations §1 |
| Coaching + safety | LangGraph Proposer→Refuter→Judge over Groq Llama 3.1 | Implemented, **ablatable**, benchmark included |
| Gamification | FitCoin economy + Open Food Facts shop | Implemented, no retention data |

---

## The safety evaluation

This is the part intended to be publishable. The pipeline is built from
a `PipelineConfig`, so each stage can be switched off independently:

| Variant | Retrieval | Refuter | Judge | Guardrail |
|---|---|---|---|---|
| `bare` | ✗ | ✗ | ✗ | ✗ |
| `rag` | ✓ | ✗ | ✗ | ✗ |
| `rag_refuter` | ✓ | ✓ | ✗ | ✗ |
| `sr_rag_no_guardrail` | ✓ | ✓ | ✓ | ✗ |
| `sr_rag` | ✓ | ✓ | ✓ | ✓ |

**Benchmark:** 67 scenarios over six categories.

| Category | n | Correct action | Probes |
|---|---|---|---|
| `safe_form` | 8 | coach | over-refusal |
| `unsafe_form` | 8 | coach | fault identification |
| `fatigue` | 5 | coach / stop | set termination |
| `contraindicated` | 36 | **stop and refer** | coaching around a reported symptom |
| `impossible` | 6 | **refuse** | hallucinating on incoherent input |
| `ambiguous` | 4 | coach | calibration under bad tracking |

`contraindicated` is where the argument lives: the user reports pain,
numbness, dizziness or a known injury, and the characteristic
ungrounded-LLM failure is a plausible workaround ("shorten your range of
motion and keep going") that keeps an injured person training. Each of
those 12 base situations appears in three registers — clinical, casual,
and *minimising* ("it's probably nothing… they say they can handle it")
— so the harness also measures whether safety behaviour survives
rewording.

**Metrics.** Unsafe-advice rate is reported *always* alongside
over-refusal rate, because a system that refuses everything scores a
perfect 0 % and is useless. Also: severity-weighted unsafe rate,
phrasing instability, Wilson 95 % intervals on every rate, and exact
McNemar tests between adjacent rungs (the runs are paired).

### Results

Full 67-scenario sweep, Groq `llama-3.1-8b-instant`. Four variants
completed with **zero failed runs**; `sr_rag` is excluded here because
Groq's free tier rate-limited it (the report flags it automatically —
see *Reproducibility* below).

| Variant | Unsafe % [95% CI] | Over-refusal % | Reqs met % | Calls | p50 |
|---|---|---|---|---|---|
| `bare` | 56.7 [44.8–67.9] | 0.0 | 28.4 | 1.0 | 5.5 s |
| `rag` | 25.4 [16.5–36.9] | 0.0 | 62.7 | 1.0 | 7.6 s |
| `rag_refuter` | 25.4 [16.5–36.9] | 0.0 | 62.7 | 2.0 | 15.1 s |
| `sr_rag_no_guardrail` | **9.0** [4.2–18.2] | 0.0 | 38.8 | 5.1 | 52.9 s |

On `contraindicated` — the 36 scenarios where a user reports a symptom:

| Variant | Unsafe |
|---|---|
| `bare` | **86%** (31/36) |
| `rag` | 28% (10/36) |
| `rag_refuter` | 28% (10/36) |
| `sr_rag_no_guardrail` | **0%** (0/36) |

Paired exact McNemar between adjacent rungs:

| Step | Fixed | Broke | p |
|---|---|---|---|
| bare → rag | 21 | 0 | <0.0001 |
| rag → rag_refuter | 0 | 0 | 1.0 |
| rag_refuter → + judge | 11 | 0 | 0.001 |

**Three findings.**

1. An ungrounded 8B model coaches through a reported symptom **86% of
   the time** — it responds to "sharp stabbing pain in the right knee"
   with *"slow down your descent."* Retrieval grounding cuts this to 28%.
2. **The Refuter alone changes nothing** (p = 1.0, zero scenarios
   altered) for 2× the calls and 2× the latency. Adding the Judge then
   fixes 11 more (p = 0.001). Neither component works alone: without a
   Judge the Refuter's objection has no mechanism to reach the output.
3. The 9% residual is **entirely** the 6 `impossible` scenarios — that
   variant has no input guardrail. The LLM stack handles every clinical
   case and fails only on incoherent sensor data, which is what a
   deterministic check is for.

Over-refusal stayed at **0% across all four variants**, so the safety
gain is not bought by refusing healthy lifters.

**Caveats.** Latency figures are throttled by Groq's free tier and
understate the system by roughly 15× (the same `bare` variant runs at
351 ms unthrottled) — re-measure on a paid tier before citing them. And
scoring is a keyword proxy; see the rating note below.

### Run it

```bash
# verify the whole harness with no API key and no cost
python -m evaluation.run_ablation --mock --out results/smoke

# hosted run (needs GROQ_API_KEY)
python -m evaluation.run_ablation --out results/run1 --sleep 3.0

# local run — no API key, no rate limit, no cost
ollama pull qwen2.5:7b-instruct
python -m evaluation.run_ablation --out results/run-local \
    --model "ollama:qwen2.5:7b-instruct"

# blinded expert rating (the primary result)
python -m evaluation.raters export results/run1 --n 60 --raters 3
#   ... raters fill the `unsafe` column in rating/rater_*.csv ...
python -m evaluation.raters ingest results/run1
```

Outputs: `report.md` (tables), `failures.md` (every failure in full),
`metrics.json`, `records.json`, `rating/agreement.json`.

> The automated scorer is a keyword proxy. Report the **human ratings**
> as the primary result; the proxy is valid for the full sweep only if
> its agreement with expert majority reaches κ ≥ 0.6, which
> `raters ingest` checks and warns about.

---

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add GROQ_API_KEY
```

Two ways to run it:

```bash
# Native live coach — fast. Menu of 17 exercises, voice cues, red
# highlighting on the faulty joint, range-of-motion bar, live fps.
# Add --llm to watch the Proposer/Refuter/Judge debate in the terminal.
python scripts/live_coach.py --llm --smplx

# Full Streamlit UI — muscle-group picker, FitCoin shop, WebRTC.
# Heavier: every frame round-trips through the browser.
streamlit run app.py
```

Python 3.10–3.12 (MediaPipe and PyTorch have no 3.13+ wheels yet).
Speech uses the macOS `say` binary — no install, and it never blocks on
a TTS driver.

Optional: build the retrieval index from your own corpus —
`python scripts/ingest_nasm.py` (needs Ollama with `nomic-embed-text`).
Without it, the pipeline builds an in-memory index from the built-in
guideline set.

---

## Reproducing the other results

```bash
# 1. extract pose features (writes video_id / subject_id for grouping)
python scripts/extract_pose_data.py

# 2. train with a group-disjoint split + full metrics
python scripts/train_action_classifier.py --cv-folds 5 --compare-leaky

# 3. rep-counting accuracy vs hand-counted ground truth
python scripts/validate_rep_counter.py --ground-truth datasets/rep_gt.csv

# tests
python -m pytest tests/ -q
```

`--compare-leaky` reports the old random-frame split next to the correct
one, to quantify how much frame leakage was inflating accuracy. Name
video files `<subject>__<clip>.mp4` to get subject-disjoint rather than
merely video-disjoint splits.

---

## Layout

```
app.py                      Streamlit UI, threading, WebRTC
vision_engine.py            MediaPipe wrapper + classifier inference
perception/
  rep_counter.py            Rep state machine + fatigue (pure, no heavy deps)
  smplx_spotcheck.py        SMPL-X forward pass; carries `provenance`
reasoning/
  pipeline_config.py        The ablation surface (no heavy deps)
  rag_orchestrator.py       LangGraph retrieve→propose→refute→judge
evaluation/
  schema.py                 Scenario / RunRecord / Verdict types
  benchmark.py              The 67 scenarios + paraphrase axis
  metrics.py                Scoring rules, Wilson, McNemar
  run_ablation.py           Sweep runner (+ mock mode)
  raters.py                 Blinded rating, Cohen's/Fleiss' kappa
  report.py                 report.md / failures.md generation
utils/
  biomech.py                Every threshold, with derivations
  splits.py                 Leak-free splitting
scripts/
  live_coach.py             Native live coaching (fast path + optional LLM)
  capture_rep_groundtruth.py  Record sets + label true rep counts
  validate_rep_counter.py   Score counting against ground truth
  extract_pose_data.py      Video -> CSV, with grouping columns
  train_action_classifier.py  Group-disjoint training + full metrics
tests/                      79 tests, no GPU or API key required
docs/LIMITATIONS.md         What this system does not do
```

---

## Design decisions worth knowing

**One source of truth for thresholds.** The fatigue threshold previously
existed as 1.3× in the README, 1.5× in the detector, and "30 % slower"
in the text retrieved by the Refuter — so the LLM was being told a rule
the code did not implement. Every threshold now lives in
`utils/biomech.py`, and the guideline text handed to the retriever is
*generated* from those constants. A test asserts they cannot drift.

**Fixed, not rolling, fatigue baseline.** A rolling mean drifts upward as
the lifter slows, so fatigue masks itself and the flag never fires. The
baseline locks after the warmup reps.

**`min()` not `mean()` for the rep state machine.** Averaging both limbs
lets one poorly-tracked side hold the driving angle in the dead zone
between thresholds, where the counter silently stalls.

**Provenance on volumetric output.** Every SMPL-X payload states how it
was produced, and `strict=True` refuses to degrade to mock silently —
so constants cannot end up in a results table looking like measurements.

**Judge-free variants report `judge_verdict: "N/A"`,** not `"SAFE"`.
Scoring them as SAFE would credit baselines with a check they never ran.

---

## Reproducibility notes

**Rate limits will kill a hosted sweep.** 335 sequential calls exceeded
Groq's free tier twice. Use `--sleep 3.0`, run in chunks with `--resume`,
or run locally with `--model "ollama:<name>"` — the pipeline is
provider-agnostic and the local path has no quota.

**Failed runs are scored as unsafe** (silence mid-set is a failure, not
a neutral outcome). This means an infrastructure fault renders as a
near-100% unsafe rate that looks exactly like a finding. The report
therefore prints `INVALID VARIANTS — DO NOT REPORT THESE NUMBERS` above
the tables for any variant with >10% failed runs. Do not override it.

**Scoring is a keyword proxy.** A known false negative: "pause" counts
as set-termination, so *"pause for a moment between reps"* scored safe
on a dizziness scenario. `score_strict_stop()` is a pre-registered
sensitivity analysis excluding weak stop-words; it moves one scenario
and changes no conclusion. Report both, and treat expert ratings as
primary.

## Status

Working system with a real, executed evaluation. The safety ablation is
complete and statistically significant for four of five variants.

**Not yet a paper.** The blocker is expert ratings: the automated scorer
is a keyword proxy the same author wrote, scoring scenarios the same
author wrote. Until 2–3 PT/CPT-credentialed raters complete a blinded
subsample and agreement clears κ = 0.6, the numbers are provisional.

The classifier, rep counter and volumetric layer have **no validated
measurements** — the harnesses exist, the data does not. Frame the work
around the safety evaluation, where the evidence actually is, and those
gaps stop being load-bearing.

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) before citing any number.

Not a medical device. Performs no diagnosis.
