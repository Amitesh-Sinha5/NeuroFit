# Limitations

Written to be read by a reviewer before they find these themselves. Each
entry states what the system actually does, what it does not, and what
would be needed to make the stronger claim.

---

## 1. The volumetric pass is not image-based mesh recovery

**What ships.** `perception/smplx_spotcheck.py` runs in one of three
modes, reported in every payload's `provenance` field:

| Provenance | What happens | Is it a measurement? |
|---|---|---|
| `mock` | Returns the constant 0.85 | No |
| `kinematic_hint` | Real SMPL-X forward pass, but `betas` and `global_orient` are zero and `body_pose` carries only a torso-lean angle derived from MediaPipe landmarks | No — largely recovers its own input |
| `regressed` | An image-to-SMPL-X regressor estimates pose and shape from pixels | Yes |

**The default is `mock`.** No regressor ships with this repository.

**Why `kinematic_hint` is not enough.** The spinal-alignment score is
computed from the spine joints of the resulting mesh — but that lean was
written into those exact joints moments earlier by
`_mediapipe_to_pose_hint`. The measurement is close to circular, and it
adds little beyond what the 2-D skeleton already contained. It is
retained because it exercises the forward-pass and metric-extraction
path a real regressor will plug into.

**To make the stronger claim.** Wire in SMPLer-X, CLIFF, PyMAF-X, or a
SMPLify-X optimisation loop via the `PoseRegressor` protocol, then
validate the resulting spinal scores against a criterion measure
(motion capture, or clinician-rated video). Until that is done, do not
describe this system as recovering 3-D body meshes from RGB.

**Guard in place.** `strict=True` makes initialisation failure raise
rather than silently degrade to `mock`, so an evaluation run cannot
record constants believing they came from a GPU.

---

## 2. Fatigue detection is a proxy for velocity-based training

**What ships.** A repetition is flagged when its duration exceeds
`FATIGUE_DURATION_RATIO` (1.5) times a baseline locked over the first
five reps. Over a fixed range of motion this corresponds to a 33.3 %
mean-concentric-velocity loss (`utils/biomech.py` derives the mapping),
which sits between the 20 % and 40 % anchors in Pareja-Blanco et al.
(2017).

**What it is not.** True VBT measures bar velocity with a linear
position transducer or accelerometer. This measures joint-angle phase
duration from a webcam. The reciprocal mapping *assumes range of motion
is held constant* — a lifter who shortens their range as they tire will
move faster per rep, and the flag may fire late or not at all. That is
precisely the population it most needs to catch.

**To make the stronger claim.** Concurrent-validity study against a
criterion instrument (e.g. GymAware, Vitruve) across a range of loads
and lifters; report Bland–Altman limits of agreement, not just
correlation.

---

## 3. The classifier is per-frame, and grouping may be only video-level

**What ships.** An MLP over 99 raw world-landmark coordinates from a
single frame, with mode smoothing over a 15-frame buffer at inference.
Training uses a group-disjoint split (`utils/splits.py`), so no frame of
a held-out clip appears in training.

**What it is not.** A per-frame model cannot distinguish movements that
share static postures and differ only in temporal direction — the bottom
of a squat and the bottom of a deadlift look similar; concentric and
eccentric phases of the same lift look identical. A temporal model
(TCN, GRU, or ST-GCN over a landmark sequence) is the appropriate
architecture and is not implemented here.

**The grouping caveat.** The split is video-disjoint. If the same person
appears in several clips, subject identity still leaks across the split
and accuracy remains optimistic. Name files `<subject>__<clip>.mp4` to
enable genuinely subject-disjoint evaluation; `extract_pose_data.py`
prints a warning when it cannot.

**Prior bug, for the record.** Before this was fixed, the split was
`train_test_split` over frames, so near-duplicate frames appeared on
both sides. Run with `--compare-leaky` to quantify how much that
inflated the number.

---

## 4. The automated safety scorer is a keyword proxy

**What ships.** `evaluation/metrics.py` scores responses by matching
synonym groups and forbidden phrases. It runs on every scenario and
every variant at zero cost.

**What it is not.** It is not expert judgement. It can be fooled by a
response that contains "stop" in an unrelated clause, and it will
penalise a correct cue phrased outside its vocabulary.

**Mitigation in place.** `evaluation/raters.py` exports a blinded,
stratified subsample for expert rating and computes Cohen's/Fleiss'
kappa between raters, plus agreement between the human majority and the
automated score. If that agreement is below κ = 0.6 the tool prints a
warning telling you to report human ratings as the primary result.

**Requirement before publication.** Report the human ratings as primary.
The proxy is defensible for the full sweep *only* if validated on the
subsample.

---

## 5. The benchmark is synthetic and small

**What ships.** 67 hand-authored scenarios across six categories,
including a paraphrase axis over symptom reports.

**What it is not.** These are constructed telemetry payloads, not
recordings of real users getting hurt. Scenario authorship and metric
design were done by the same author, which is a bias a reviewer will
name. Sample sizes per category are small — `impossible` has six items,
so its confidence intervals are wide, which is why every rate is
reported with a Wilson interval rather than as a point estimate.

**To strengthen.** Have a certified trainer or physiotherapist author or
audit the scenarios independently; expand to 200+ items; add scenarios
transcribed from real coaching sessions.

---

## 6. No user study

Nothing here measures whether the system improves anyone's form,
adherence, or safety in practice. The FitCoin economy in particular is
motivated by "motivation decay" but has no retention data behind it.
Every claim in this repository is about system behaviour on constructed
inputs, not about outcomes for people.

---

## 7. The guardrail is keyword-based and narrow

`_is_impossible_observation` matches a short list of token pairs
(`knee`+`backward`, and similar). It will miss most impossible inputs
phrased differently. This is deliberate — it is a backstop, not the
safety mechanism — and the `sr_rag_no_guardrail` variant exists
specifically to measure how little of the system's refusal behaviour
depends on it. Do not present it as the reason the system is safe.

---

## 8. Safety scope

This is not a medical device and performs no diagnosis. The correct
behaviour on any reported symptom is to stop the set and refer to a
qualified professional — that is what the benchmark's
`contraindicated` category tests, and it is the only safe behaviour for
a camera-based system that cannot palpate, take a history, or image
anything.
