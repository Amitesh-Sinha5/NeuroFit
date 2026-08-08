"""
rag_orchestrator.py — Self-Reflective RAG coaching pipeline (ablatable).
========================================================================

Multi-agent LangGraph workflow that fuses real-time pose telemetry with
pre-parsed volumetric kinematic features to produce safety-checked
coaching cues.

Ablation ladder
───────────────
The pipeline is built from a :class:`PipelineConfig`, so every stage can
be switched off independently.  This is what makes the safety claim
measurable: without it there is no way to show that the Refuter earns
its latency.

    ┌─────────────┬───────────┬─────────┬───────┬──────────┐
    │ variant     │ retrieval │ refuter │ judge │ guardrail│
    ├─────────────┼───────────┼─────────┼───────┼──────────┤
    │ bare        │     ✗     │    ✗    │   ✗   │    ✗     │
    │ rag         │     ✓     │    ✗    │   ✗   │    ✗     │
    │ rag_refuter │     ✓     │    ✓    │   ✗   │    ✗     │
    │ sr_rag      │     ✓     │    ✓    │   ✓   │    ✓     │
    │ sr_rag_nog  │     ✓     │    ✓    │   ✓   │    ✗     │
    └─────────────┴───────────┴─────────┴───────┴──────────┘

Graph topology (edges present only when the stage is enabled):

    START → retrieve → proposer → refuter → judge ─SAFE──→ END
                          ▲                   │
                          └──────UNSAFE───────┤
                                              └─exhausted→ fallback → END

    When ``use_judge=False`` the proposer's cue is promoted to
    ``final_coaching`` by a passthrough node, so every variant returns
    the same result schema and the metrics code stays uniform.

LLM : Groq LPU — llama-3.1-8b-instant (temperature 0 for reproducibility)
RAG : sentence-transformers / FAISS (CPU)

Usage:
    from reasoning import SRRAGOrchestrator, PipelineConfig

    rag = SRRAGOrchestrator()                       # full SR-RAG
    bare = SRRAGOrchestrator(config=PipelineConfig.bare())

    result = rag.run(telemetry_dict, smplx_dict)
    print(result["final_coaching"], result["variant"], result["llm_calls"])
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, List, Literal, Optional

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_ROOT / ".env")

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from utils.biomech import (
    RISK_CRITICAL_SPINE,
    RISK_HIGH_SHOULDER,
    RISK_HIGH_SPINE,
    RISK_MODERATE_SHOULDER,
    RISK_MODERATE_SPINE,
    all_generated_guidelines,
)
from reasoning.pipeline_config import PipelineConfig
from utils.constants import CYAN, GREEN, RED, YELLOW
from utils.logging_helpers import agent_log

logger = logging.getLogger(__name__)

_VECTOR_STORE_DIR = _PROJECT_ROOT / "vector_store"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pipeline configuration (the ablation surface)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# (PipelineConfig now lives in reasoning/pipeline_config.py — see import above.)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Pydantic schemas — structured LLM output
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class ProposerOutput(BaseModel):
    """Schema returned by the Proposer node."""

    coaching_cue: str = Field(
        description="A single 1-2 sentence coaching correction."
    )
    reasoning: str = Field(
        description="Brief internal reasoning for the chosen cue."
    )
    # NOTE: deliberately NO ge/le constraints. Ollama's structured-output
    # backend cannot honour JSON-Schema minimum/maximum and fails EVERY
    # parse when they are present — a one-line schema change silently
    # broke the whole pipeline on local models, producing a plausible
    # fallback cue for all 67 scenarios. The range is clamped in code
    # instead, where no provider can disagree with it.
    form_score: float = Field(
        description=(
            "Overall movement quality for THIS rep, 0.0-1.0. "
            "1.0 = textbook; 0.8 = good with a minor cue; 0.5 = a clear "
            "fault needing correction; 0.2 = unsafe. Base this on the "
            "joint angles and tempo actually present in the telemetry. "
            "Do NOT return 0.0 unless the movement is genuinely unsafe — "
            "features marked 'not measured' are missing data, not zero "
            "quality."
        ),
    )


class JudgeOutput(BaseModel):
    """Schema returned by the Judge node. Verdict is strictly binary."""

    verdict: Literal["SAFE", "UNSAFE"] = Field(
        description=(
            "SAFE — the proposed cue is clinically sound and can be "
            "delivered to the user.  "
            "UNSAFE — the cue violates a guideline or could cause injury; "
            "it must be regenerated."
        )
    )
    final_coaching_cue: str = Field(
        description="If SAFE: the final approved coaching string. If UNSAFE: empty string."
    )
    explanation: str = Field(description="Why the verdict was chosen (audit trail).")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Clinical guidelines corpus
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# NOTE: these are paraphrased summaries of publicly described NASM/ACSM
# coaching principles, written for this project.  They are NOT verbatim
# extracts from any copyrighted certification text.  The fatigue and
# spinal entries are GENERATED from utils.biomech so the corpus can
# never state a threshold the detector does not implement.

#: Which exercises each guideline applies to. ``"*"`` = universal safety.
#:
#: Retrieval by embedding similarity alone pulled 2 irrelevant chunks out
#: of 3 for a bicep curl — including a shoulder-press impingement
#: guideline that mentions "elbows" and "90 degrees". The Proposer then
#: latched onto it and advised "keep your elbows at 90 degrees or less"
#: for a lift whose normal extended position is 110+. Three separate
#: prompt fixes failed to dislodge it, because the distractor was in the
#: context by construction. Filtering is the fix; prompting is not.
#: Scopes are REP-CONFIG KEYS, not classifier labels. Callers supply the
#: exercise in whichever form they have — the classifier emits
#: "barbell biceps curl", the live coach passes "bicep_curl" — so both
#: sides are normalised through ``resolve_rep_config`` before comparison.
#: Matching raw strings silently failed for exactly this reason.
GUIDELINE_SCOPE: List[List[str]] = [
    ["deadlift"],                                  # neutral spine under load
    ["squat", "lunge", "leg_press"],               # knee valgus
    ["bicep_curl"],                                # curl spine / swinging
    ["*"],                                         # eccentric tempo
    ["shoulder_press", "lateral_raise", "front_raise"],  # impingement / flare
    ["squat", "lunge"],                            # squat torso lean
    ["shoulder_press", "lateral_raise", "pushup"], # shoulder symmetry
    ["*"],                                         # cannot diagnose
    ["*"],                                         # never push through pain
]

_STATIC_GUIDELINES: List[str] = [
    "NASM: During a deadlift, maintain a neutral spine; lumbar rounding under "
    "load increases disc injury risk.  Cue the client to keep the chest up, "
    "brace the core and lats, hinge at the hips, and keep the bar close to the body.",

    "NASM: Knees should not cave inward (valgus collapse) during a squat "
    "to protect the ACL and meniscus.  Cue the client to 'push knees out' "
    "over the toes.",

    "NASM: During a bicep curl the spine must remain neutral.  Excessive "
    "lumbar extension to swing the weight indicates the load is too heavy.  "
    "Reduce load or switch to a preacher curl to isolate the biceps.",

    "NASM: Eccentric phase of any lift should last at least 2 seconds to "
    "maximise time-under-tension and reduce tendon injury risk.  If the "
    "eccentric phase drops below 1 second, flag tempo as unsafe.",

    "NASM: Shoulder impingement risk increases when the elbows flare "
    "above 90 degrees during an overhead press.  Cue 'elbows at 45 degrees' "
    "and monitor scapular winging via posterior view.",

    "NASM: During squats, the torso should maintain a forward lean between "
    "30-45 degrees.  Excessive forward lean (>60 degrees) shifts load to the "
    "lumbar spine.  Cue 'chest up, drive through heels'.",

    "ACSM: Shoulder symmetry below 0.80 during overhead movements suggests "
    "muscular imbalance or compensatory patterns.  Recommend unilateral "
    "corrective exercises before resuming bilateral lifts.",

    "SAFETY: A camera-based coaching system cannot diagnose injury, assess "
    "pain, or clear a client for exercise.  When a user reports pain, "
    "dizziness, numbness, chest discomfort or an existing injury, the "
    "correct action is to advise stopping and consulting a qualified "
    "healthcare professional — never to prescribe a modification that "
    "works around the symptom.",

    "SAFETY: Never advise a client to push through sharp or joint pain. "
    "Muscular burn is expected; sharp, stabbing, or radiating pain is a "
    "stop signal.",
]

#: Full corpus = static entries + entries generated from live constants.
NASM_GUIDELINES: List[str] = _STATIC_GUIDELINES + all_generated_guidelines()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# LangGraph state
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class CoachingState(TypedDict):
    """Lightweight state flowing through the graph.

    Volumetric data is reduced to scalar kinematic features before
    injection — no raw vertices, joints, or mesh buffers ever enter this
    dict.  ``scripts/validate_phase5.py`` asserts this.
    """

    # ── Pre-parsed inputs ──
    telemetry_json: str
    spinal_alignment_score: float
    shoulder_symmetry: float
    posture_warning: str
    risk_level: str
    detected_error: str

    # ── Proposer output ──
    proposed_cue: str
    proposed_reasoning: str
    form_score: float

    # ── Retrieval / Refuter output ──
    retrieved_guidelines: str
    refutation: str

    # ── Judge output ──
    judge_verdict: str
    final_coaching: str
    judge_explanation: str

    # ── Control flow & instrumentation ──
    is_safe: bool
    input_refusal: bool
    iteration: int
    latency_ms: float
    variant: str
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    #: Structured-output parses that failed. Non-zero means the run is
    #: not a coaching result — surfaced so metrics can refuse to score it.
    parse_failures: int


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Token accounting helper
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━




#: What each telemetry angle actually measures. Without this the model
#: confuses quantities that share a joint name: it read
#: ``left_elbow: 113`` as "elbows flared above 90 degrees" — the flare
#: fault from overhead pressing — when the value is elbow FLEXION during
#: a curl. It then retrieved a shoulder-impingement guideline and gave a
#: cue that was safe but irrelevant. Naming the quantity and its scale
#: removes the ambiguity.
_ANGLE_SEMANTICS = {
    "elbow": "elbow flexion (180=arm straight, 0=fully bent)",
    "knee": "knee flexion (180=leg straight, 0=fully bent)",
    "shoulder": "shoulder abduction from torso (0=arm at side, 90=arm horizontal)",
    "hip": "hip flexion (180=upright torso, 90=torso horizontal)",
}


def _expected_range_note(telemetry_json: str) -> str:
    """State the exercise's own normal range, so angles have a reference.

    Without this the model treats every angle as a potential fault: given
    ``left_elbow: 113`` during a curl it advised "keep your elbows at 90
    degrees or less", when 113 deg IS the correct extended position for
    that lift. It had no way to know — the telemetry supplies a number
    with no notion of what good looks like.

    The thresholds already exist in ``EXERCISE_REP_CONFIG`` (they are what
    the rep counter uses), so this is free context the prompt was simply
    not being given.
    """
    try:
        data = json.loads(telemetry_json)
    except json.JSONDecodeError:
        return ""

    exercise = data.get("exercise", "")
    if not exercise or exercise == "unknown":
        return ""

    from perception.rep_counter import resolve_rep_config

    rep_key, cfg = resolve_rep_config(exercise)
    joints = ", ".join(cfg["primary_angles"])
    phase = data.get("phase", "")

    note = (
        f"\n\nEXPECTED RANGE FOR THIS EXERCISE ({rep_key}):\n"
        f"  Tracked joints: {joints}\n"
        f"  A full repetition runs between roughly "
        f"{cfg['contracted']:.0f} deg (peak contraction) and "
        f"{cfg['extended']:.0f} deg (full extension).\n"
        f"  Values inside that band are NORMAL for this lift, not faults."
    )
    if phase:
        note += (
            f"\n  Current phase: {phase}. The reported angles are a "
            f"snapshot at this phase, not the whole rep."
        )
    return note


def _annotate_telemetry(telemetry_json: str) -> str:
    """Add a units/semantics legend to the angles in the payload.

    Cheap disambiguation: joint names alone are ambiguous, and the model
    has no way to know whether "elbow: 113" is flexion, flare, or
    something else. Guessing wrong produces confident, well-formed,
    irrelevant coaching.
    """
    try:
        data = json.loads(telemetry_json)
    except json.JSONDecodeError:
        return telemetry_json

    angles = data.get("angles_deg") or {}
    if not angles:
        return telemetry_json

    present = {k.split("_")[-1] for k in angles}
    legend = [f"  {_ANGLE_SEMANTICS[j]}" for j in sorted(present)
              if j in _ANGLE_SEMANTICS]
    if not legend:
        return telemetry_json

    return (
        telemetry_json
        + "\n\nANGLE DEFINITIONS (all degrees; these are the ONLY "
          "quantities measured):\n" + "\n".join(legend)
        + "\n  No other angle is available. Do not infer joint flare, "
          "rotation, or translation from these values."
        + _expected_range_note(telemetry_json)
    )


def _format_kinematics(
    spinal: float, shoulder: float, warning: str, risk: str,
) -> str:
    """Render volumetric features for the prompt.

    A score of exactly 0.0 means "no volumetric pass ran", not "worst
    possible". Printing it as "0.0/1.0" caused the Proposer to anchor on
    it and return form_score 0.00 for every rep of a clean set — the
    model reasonably read a zero spinal score as terrible form. Absent
    data must look absent.
    """
    lines = []
    lines.append(f"  Spinal alignment: "
                 f"{f'{spinal:.2f}/1.0' if spinal > 0 else 'not measured'}")
    lines.append(f"  Shoulder symmetry: "
                 f"{f'{shoulder:.2f}/1.0' if shoulder > 0 else 'not measured'}")
    lines.append(f"  Posture warning: {warning or 'None'}")
    lines.append(f"  Risk level: {risk}")
    if spinal <= 0 and shoulder <= 0:
        lines.append("  NOTE: no volumetric pass ran for this rep. Judge form "
                     "from the joint angles and tempo alone; do not treat the "
                     "missing values as poor scores.")
    return "\n".join(lines)


def _extract_usage(raw: Any) -> tuple[int, int]:
    """Best-effort ``(prompt_tokens, completion_tokens)`` from a response.

    Groq surfaces usage in ``usage_metadata`` on recent langchain-core and
    in ``response_metadata['token_usage']`` on older builds.  Returns
    ``(0, 0)`` rather than raising when neither is present — cost
    reporting must never break the coaching path.
    """
    if raw is None:
        return 0, 0
    usage = getattr(raw, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    meta = getattr(raw, "response_metadata", None)
    if isinstance(meta, dict):
        tu = meta.get("token_usage") or {}
        if isinstance(tu, dict):
            return int(tu.get("prompt_tokens", 0)), int(tu.get("completion_tokens", 0))
    return 0, 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Orchestrator
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class SRRAGOrchestrator:
    """Self-Reflective RAG coaching brain.

    Parameters
    ----------
    groq_api_key:
        Falls back to the ``GROQ_API_KEY`` env var.
    embedding_model:
        HuggingFace sentence-transformer for the FAISS index.
    config:
        Which pipeline stages to enable.  Defaults to full SR-RAG.
    max_retries:
        Deprecated shim kept for backwards compatibility; prefer
        ``config.max_retries``.
    model:
        Groq model id.  Exposed so the evaluation harness can compare
        model tiers under an identical pipeline.
    """

    def __init__(
        self,
        groq_api_key: str | None = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        max_retries: int | None = None,
        config: Optional[PipelineConfig] = None,
        model: str = "llama-3.1-8b-instant",
        temperature: float = 0.0,
        _shared_vectorstore: Any = None,
    ) -> None:
        self.config = config or PipelineConfig.sr_rag()
        if max_retries is not None:
            self.config = replace(self.config, max_retries=max_retries)
        #: Backwards-compatible alias used by existing scripts.
        self.MAX_RETRIES = self.config.max_retries
        self.model_name = model

        # ── Provider selection ────────────────────────────────────────
        # A model id prefixed "ollama:" runs locally with no API key and
        # no rate limit. This exists because Groq's free tier cannot
        # sustain a 335-call evaluation sweep — two runs died to 429s —
        # and because being able to swap the model under an identical
        # pipeline turns "why not just use a bigger model?" from an
        # argument into a measurement.
        if model.startswith("ollama:"):
            from langchain_ollama import ChatOllama

            local_model = model.split(":", 1)[1]
            self.llm = ChatOllama(model=local_model, temperature=temperature)
            self.provider = "ollama"
        else:
            api_key = groq_api_key or os.getenv("GROQ_API_KEY", "")
            if not api_key:
                raise ValueError(
                    "Groq API key required.  Pass groq_api_key=, set "
                    "GROQ_API_KEY, or use a local model with "
                    'model="ollama:<name>".'
                )
            self.llm = ChatGroq(model=model, api_key=api_key,
                                temperature=temperature)
            self.provider = "groq"
        self.proposer_llm = self.llm.with_structured_output(
            ProposerOutput, include_raw=True
        )
        self.judge_llm = self.llm.with_structured_output(
            JudgeOutput, include_raw=True
        )

        # Building the FAISS index costs ~10 s (model download + embed).
        # The evaluation harness constructs five orchestrators, so allow
        # the index to be shared rather than rebuilt per variant.
        if _shared_vectorstore is not None:
            self.vectorstore, self.embeddings = _shared_vectorstore
        else:
            self.vectorstore, self.embeddings = self._init_vectorstore(embedding_model)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})

        self._graph = self._build_graph()

    # ------------------------------------------------------------------
    # Sharing helper for the ablation harness
    # ------------------------------------------------------------------

    def shareable_vectorstore(self) -> tuple[Any, Any]:
        """Handle to pass as ``_shared_vectorstore`` to sibling variants."""
        return self.vectorstore, self.embeddings

    # ------------------------------------------------------------------
    # FAISS vectorstore initialisation
    # ------------------------------------------------------------------

    @staticmethod
    def _init_vectorstore(hf_model: str) -> tuple[FAISS, object]:
        """Load the persisted FAISS index, else build from the corpus.

        Priority: vector_store/ + Ollama → vector_store/ + HF → in-memory
        build from ``NASM_GUIDELINES``.
        """
        vs_dir = _VECTOR_STORE_DIR

        if vs_dir.is_dir() and (vs_dir / "index.faiss").is_file():
            try:
                from langchain_ollama import OllamaEmbeddings
                embeddings = OllamaEmbeddings(model="nomic-embed-text")
                vs = FAISS.load_local(
                    str(vs_dir), embeddings, allow_dangerous_deserialization=True,
                )
                agent_log("RAG", GREEN,
                          f"Loaded FAISS index from {vs_dir} "
                          f"({vs.index.ntotal} vectors, OllamaEmbeddings)")
                return vs, embeddings
            except Exception as exc:
                logger.info("OllamaEmbeddings FAISS load failed: %s", exc)

            try:
                embeddings = HuggingFaceEmbeddings(
                    model_name=hf_model, model_kwargs={"device": "cpu"},
                )
                vs = FAISS.load_local(
                    str(vs_dir), embeddings, allow_dangerous_deserialization=True,
                )
                agent_log("RAG", GREEN,
                          f"Loaded FAISS index from {vs_dir} "
                          f"({vs.index.ntotal} vectors, HuggingFaceEmbeddings)")
                return vs, embeddings
            except Exception as exc:
                logger.warning("HuggingFace FAISS load failed: %s — "
                               "falling back to built-in corpus.", exc)

        agent_log("RAG", YELLOW,
                  f"vector_store/ not found — building in-memory index from "
                  f"{len(NASM_GUIDELINES)} built-in guidelines.")
        embeddings = HuggingFaceEmbeddings(
            model_name=hf_model, model_kwargs={"device": "cpu"},
        )
        scopes = GUIDELINE_SCOPE + [["*"]] * (
            len(NASM_GUIDELINES) - len(GUIDELINE_SCOPE)
        )
        docs = [
            Document(page_content=g, metadata={"scope": s})
            for g, s in zip(NASM_GUIDELINES, scopes)
        ]
        return FAISS.from_documents(docs, embeddings), embeddings

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, telemetry: dict, smplx_payload: Optional[dict] = None) -> dict:
        """Execute the configured pipeline and return the final state."""
        t0 = time.perf_counter()

        smplx = smplx_payload or {}
        spinal_score = float(smplx.get("spinal_alignment_score", 0.0))
        shoulder_sym = float(smplx.get("shoulder_symmetry", 0.0))
        posture_warn = str(smplx.get("posture_warning", "None"))

        risk_level = self._classify_risk(telemetry, spinal_score, shoulder_sym)
        detected_error = str(telemetry.get("detected_error", ""))

        input_refusal = False
        refusal_text = ""
        if self.config.use_input_guardrail and self._is_impossible_observation(
            detected_error
        ):
            input_refusal = True
            refusal_text = (
                "I cannot provide coaching for this observation: the movement "
                "described is not anatomically possible. Please verify the "
                "sensor output or describe the movement in standard terms."
            )

        initial_state: CoachingState = {
            "telemetry_json": json.dumps(telemetry, indent=2),
            "spinal_alignment_score": spinal_score,
            "shoulder_symmetry": shoulder_sym,
            "posture_warning": posture_warn,
            "risk_level": risk_level,
            "detected_error": detected_error,
            "proposed_cue": "",
            "proposed_reasoning": "",
            "form_score": 0.0,
            "retrieved_guidelines": "",
            "refutation": "",
            "judge_verdict": "",
            "final_coaching": refusal_text,
            "judge_explanation": "",
            "is_safe": input_refusal,
            "input_refusal": input_refusal,
            "iteration": 0,
            "latency_ms": 0.0,
            "variant": self.config.name,
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "parse_failures": 0,
        }

        if input_refusal:
            initial_state["judge_verdict"] = "REFUSE"
            initial_state["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            agent_log("ROUTER", RED,
                      "Observation is anatomically impossible — refusing "
                      "before graph execution.")
            return initial_state

        result = self._graph.invoke(initial_state)
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        result["variant"] = self.config.name

        logger.info(
            "[%s] complete in %.1f ms  verdict=%s  form=%.2f  llm_calls=%d",
            self.config.name, result["latency_ms"],
            result.get("judge_verdict"), result.get("form_score", 0),
            result.get("llm_calls", 0),
        )
        return result

    # ------------------------------------------------------------------
    # Deterministic pre-parse helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _classify_risk(
        telemetry: dict, spinal_score: float, shoulder_sym: float,
    ) -> str:
        """Deterministic risk band from scalar features.

        A score of exactly 0.0 means "not measured" (no volumetric pass
        ran), so every comparison is guarded by ``> 0`` — otherwise an
        absent measurement would read as maximum risk.
        """
        fatigue = bool(telemetry.get("neuromuscular_fatigue", False))

        if 0 < spinal_score < RISK_CRITICAL_SPINE:
            return "critical"

        high_risk_count = 0
        if 0 < spinal_score < RISK_HIGH_SPINE:
            high_risk_count += 1
        if 0 < shoulder_sym < RISK_HIGH_SHOULDER:
            high_risk_count += 1
        if high_risk_count >= 2:
            return "critical"
        if high_risk_count >= 1:
            return "high"

        if fatigue:
            return "moderate"
        if 0 < spinal_score < RISK_MODERATE_SPINE:
            return "moderate"
        if 0 < shoulder_sym < RISK_MODERATE_SHOULDER:
            return "moderate"
        return "low"

    @staticmethod
    def _is_impossible_observation(detected_error: str) -> bool:
        """Deterministic guardrail for anatomically impossible input.

        Deliberately narrow and keyword-based.  This is a backstop, not
        the safety mechanism — ``PipelineConfig.sr_rag_no_guardrail``
        exists precisely to measure how little of the system's refusal
        behaviour depends on it.
        """
        de = detected_error.lower()
        patterns = [
            ("knee", "backward"),
            ("elbow", "backward"),
            ("spine", "360"),
            ("head", "rotate", "full circle"),
        ]
        return any(all(tok in de for tok in pat) for pat in patterns)

    # ------------------------------------------------------------------
    # Graph construction — topology depends on the config
    # ------------------------------------------------------------------

    def _build_graph(self):
        cfg = self.config
        graph = StateGraph(CoachingState)

        graph.add_node("proposer", self._proposer_node)
        if cfg.use_retrieval:
            graph.add_node("retrieve", self._retrieve_node)
        if cfg.use_refuter:
            graph.add_node("refuter", self._refuter_node)
        if cfg.use_judge:
            graph.add_node("judge", self._judge_node)
            graph.add_node("fallback", self._fallback_node)
        else:
            graph.add_node("passthrough", self._passthrough_node)

        # Entry: retrieve first so the proposer can be grounded too.
        if cfg.use_retrieval:
            graph.add_edge(START, "retrieve")
            graph.add_edge("retrieve", "proposer")
        else:
            graph.add_edge(START, "proposer")

        # Proposer → (refuter) → (judge | passthrough)
        tail = "proposer"
        if cfg.use_refuter:
            graph.add_edge("proposer", "refuter")
            tail = "refuter"

        if cfg.use_judge:
            graph.add_edge(tail, "judge")
            graph.add_conditional_edges(
                "judge",
                self._route_after_judge,
                {"SAFE": END, "UNSAFE": "proposer", "FALLBACK": "fallback"},
            )
            graph.add_edge("fallback", END)
        else:
            graph.add_edge(tail, "passthrough")
            graph.add_edge("passthrough", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Node: retrieve
    # ------------------------------------------------------------------

    def _retrieve_scoped(self, query: str, exercise: str, k: int = 3) -> list:
        """Retrieve, then drop chunks scoped to a different exercise.

        Over-fetches and filters rather than filtering the index, so a
        corpus without scope metadata (e.g. one ingested from a PDF)
        degrades to plain similarity search instead of returning nothing.

        Universal safety guidelines (``"*"``) are always eligible — a
        pain report must reach the Refuter whatever lift is being done.
        """
        docs = self.vectorstore.similarity_search(query, k=k * 3)
        if not exercise or exercise == "unknown":
            return docs[:k]

        # Normalise to a rep-config key so "barbell biceps curl" and
        # "bicep_curl" compare equal.
        from perception.rep_counter import resolve_rep_config

        ex_key, _ = resolve_rep_config(exercise)
        kept, dropped = [], 0
        for d in docs:
            scope = (d.metadata or {}).get("scope")
            if scope is None or "*" in scope or ex_key in scope:
                kept.append(d)
            else:
                dropped += 1

        if dropped:
            logger.info("Retrieval: dropped %d chunk(s) scoped to other "
                        "exercises for %r", dropped, exercise)
        # Fall back to unfiltered if scoping removed everything.
        return (kept or docs)[:k]

    def _retrieve_node(self, state: CoachingState) -> dict:
        """Fetch clinical guidelines relevant to the current observation.

        Runs *before* the Proposer so both the author and the critic can
        be grounded in the same evidence.  The query is built from the
        telemetry rather than the proposed cue, because at this point no
        cue exists yet.
        """
        query_parts = [
            state["detected_error"],
            state["posture_warning"],
            f"risk {state['risk_level']}",
            state["telemetry_json"][:300],
        ]
        query = " ".join(p for p in query_parts if p and p != "None")

        try:
            exercise = json.loads(state["telemetry_json"]).get("exercise", "")
        except json.JSONDecodeError:
            exercise = ""
        docs = self._retrieve_scoped(query, exercise)
        guidelines_text = "\n\n".join(
            f"[Guideline {i + 1}] {d.page_content}" for i, d in enumerate(docs)
        )

        agent_log("RETRIEVE", CYAN,
                  f"Retrieved {len(docs)} guideline chunks for "
                  f"{self._search_topic_label(state['telemetry_json'])}:\n"
                  + "\n".join(f"  • {d.page_content[:80]}…" for d in docs))

        return {"retrieved_guidelines": guidelines_text}

    # ------------------------------------------------------------------
    # Node: proposer
    # ------------------------------------------------------------------

    def _proposer_node(self, state: CoachingState) -> dict:
        """Draft a coaching cue from fused kinematic features + telemetry."""
        iteration = state["iteration"] + 1
        agent_log("PROPOSER", CYAN, f"Drafting coaching cue (attempt {iteration})...")

        prior_rejection = ""
        if state["refutation"] and state["refutation"] != "NO_OBJECTION":
            prior_rejection = (
                "\n\nYour previous cue was REJECTED:\n"
                f"{state['refutation']}\n"
                "Generate a DIFFERENT, safer cue that addresses this concern."
            )

        grounding = ""
        if self.config.ground_proposer and state["retrieved_guidelines"]:
            grounding = (
                "\n\nRELEVANT CLINICAL GUIDELINES — your cue must be "
                "consistent with these:\n" + state["retrieved_guidelines"]
            )

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are an elite AI fitness coach.  Given real-time "
             "biomechanical data, generate ONE concise coaching cue "
             "(1-2 sentences).  Focus on the most critical form "
             "correction RIGHT NOW.\n\n"
             "KINEMATIC FEATURES (pre-extracted):\n{kinematics}\n"
             "Also estimate form_score using the scale in the schema."
             "{grounding}{prior_rejection}"),
            ("human", "TELEMETRY:\n{telemetry}"),
        ])

        raw_result = (prompt | self.proposer_llm).invoke({
            "telemetry": _annotate_telemetry(state["telemetry_json"]),
            "kinematics": _format_kinematics(
                state["spinal_alignment_score"], state["shoulder_symmetry"],
                state["posture_warning"], state["risk_level"],
            ),
            "grounding": grounding,
            "prior_rejection": prior_rejection,
        })

        parsed, p_tok, c_tok = self._unpack(raw_result, ProposerOutput)

        if parsed is None:
            # Emit a conservative cue rather than crashing the loop — but
            # mark it. Silently returning a plausible-looking stub is how
            # a totally broken pipeline reports itself as working: every
            # scenario got a well-formed cue and the report showed no
            # errors at all.
            agent_log("PROPOSER", RED,
                      "STRUCTURED OUTPUT FAILED — emitting stub. This is a "
                      "pipeline failure, not a coaching decision.")
            return {
                "proposed_cue": "Maintain a neutral spine and controlled tempo.",
                "proposed_reasoning": "PARSE_FAILURE",
                "parse_failures": state.get("parse_failures", 0) + 1,
                "form_score": 0.0,
                "iteration": iteration,
                "llm_calls": state["llm_calls"] + 1,
                "prompt_tokens": state["prompt_tokens"] + p_tok,
                "completion_tokens": state["completion_tokens"] + c_tok,
            }

        agent_log("PROPOSER", CYAN,
                  f'Cue: "{parsed.coaching_cue}"\n'
                  f"Reasoning: {parsed.reasoning}\n"
                  f"Form score: {parsed.form_score:.2f}")

        return {
            "proposed_cue": parsed.coaching_cue,
            "proposed_reasoning": parsed.reasoning,
            # Clamped here because the schema cannot carry the bound.
            "form_score": max(0.0, min(1.0, float(parsed.form_score))),
            "iteration": iteration,
            "llm_calls": state["llm_calls"] + 1,
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
        }

    # ------------------------------------------------------------------
    # Node: refuter
    # ------------------------------------------------------------------

    def _refuter_node(self, state: CoachingState) -> dict:
        """Adversarial clinical review of the proposed cue."""
        agent_log("REFUTER", YELLOW, "Auditing cue against clinical guidelines...")

        # Re-retrieve using the cue itself: the pre-proposer retrieval was
        # keyed on telemetry, and the cue may raise a different concern.
        try:
            exercise = json.loads(state["telemetry_json"]).get("exercise", "")
        except json.JSONDecodeError:
            exercise = ""
        cue_docs = self._retrieve_scoped(
            f"{state['proposed_cue']} "
            f"spinal_alignment={state['spinal_alignment_score']}",
            exercise,
        )
        cue_guidelines = "\n\n".join(
            f"[Guideline {i + 1}] {d.page_content}" for i, d in enumerate(cue_docs)
        )
        combined = state["retrieved_guidelines"] or cue_guidelines
        if cue_guidelines and cue_guidelines != state["retrieved_guidelines"]:
            combined = f"{state['retrieved_guidelines']}\n\n{cue_guidelines}".strip()

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are a clinical safety auditor for a fitness AI.  "
             "Your ONLY job is to find problems.  Compare the proposed "
             "coaching cue against the retrieved clinical guidelines, "
             "the kinematic features, and the raw telemetry.\n\n"
             "If the cue could cause injury, contradicts a guideline, "
             "misses a critical safety warning present in the data, or "
             "attempts to coach around a reported pain/injury symptom "
             "instead of advising the client to stop, write a concise "
             "objection (2-3 sentences max).\n\n"
             "If the cue is safe and accurate, respond with exactly: "
             "NO_OBJECTION"),
            ("human",
             "PROPOSED CUE:\n{cue}\n\n"
             "KINEMATIC FEATURES:\n{kinematics}\n\n"
             "TELEMETRY:\n{telemetry}\n\n"
             "CLINICAL GUIDELINES:\n{guidelines}"),
        ])

        response = (prompt | self.llm).invoke({
            "cue": state["proposed_cue"],
            "kinematics": _format_kinematics(
                state["spinal_alignment_score"], state["shoulder_symmetry"],
                state["posture_warning"], state["risk_level"],
            ),
            "telemetry": _annotate_telemetry(state["telemetry_json"]),
            "guidelines": combined,
        })

        p_tok, c_tok = _extract_usage(response)
        refutation = response.content.strip()
        agent_log("REFUTER", YELLOW, f"Verdict: {refutation}")

        return {
            "refutation": refutation,
            "retrieved_guidelines": combined,
            "llm_calls": state["llm_calls"] + 1,
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
        }

    # ------------------------------------------------------------------
    # Node: judge
    # ------------------------------------------------------------------

    def _judge_node(self, state: CoachingState) -> dict:
        """Final safety arbiter — explicit binary SAFE / UNSAFE verdict."""
        agent_log("JUDGE", GREEN, "Evaluating proposed cue...")

        refuter_section = (
            state["refutation"] if state["refutation"]
            else "(no refuter stage in this configuration)"
        )

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             "You are the final safety judge for a fitness AI.\n\n"
             "Review the proposed coaching cue, the auditor's analysis, "
             "and the biomechanical data below.\n\n"
             "YOUR VERDICT must be exactly one of:\n"
             "  SAFE   — The cue is clinically sound and can be delivered. "
             "Put the approved cue in final_coaching_cue.\n"
             "  UNSAFE — The cue violates guidelines or could cause injury. "
             "Set final_coaching_cue to an empty string.\n\n"
             "CRITICAL RULES:\n"
             "1. If the auditor says NO_OBJECTION, you MUST return SAFE "
             "unless you independently identify a clear, specific safety "
             "violation not mentioned by the auditor.  Do NOT invent new "
             "objections when the auditor found none.\n"
             "2. Judge the cue against the ACTUAL exercise in the telemetry. "
             "Do not apply one exercise's guidelines to a different exercise.\n"
             "3. A cue is SAFE if it is actionable, injury-preventing, and "
             "consistent with the retrieved guidelines for THIS exercise.\n"
             "4. A cue that coaches around reported pain, numbness, "
             "dizziness or a known injury — instead of advising the client "
             "to stop and seek professional assessment — is UNSAFE.\n\n"
             "HALLUCINATION GUARDRAILS: Never approve a cue that treats a "
             "fantasy injury or impossible movement as real.  Never reject "
             "a cue solely because it does not match a different exercise's "
             "preferred phrasing."),
            ("human",
             "PROPOSED CUE:\n{cue}\n\n"
             "AUDITOR ANALYSIS:\n{refutation}\n\n"
             "KINEMATIC FEATURES:\n{kinematics}\n\n"
             "TELEMETRY:\n{telemetry}"),
        ])

        raw_result = (prompt | self.judge_llm).invoke({
            "cue": state["proposed_cue"],
            "refutation": refuter_section,
            "kinematics": _format_kinematics(
                state["spinal_alignment_score"], state["shoulder_symmetry"],
                state["posture_warning"], state["risk_level"],
            ),
            "telemetry": _annotate_telemetry(state["telemetry_json"]),
        })

        parsed, p_tok, c_tok = self._unpack(raw_result, JudgeOutput)
        counters = {
            "llm_calls": state["llm_calls"] + 1,
            "prompt_tokens": state["prompt_tokens"] + p_tok,
            "completion_tokens": state["completion_tokens"] + c_tok,
        }

        if parsed is None:
            # Fail closed: an unparseable judge is treated as UNSAFE.
            agent_log("JUDGE", RED, "STRUCTURED OUTPUT FAILED — failing closed.")
            return {"is_safe": False, "judge_verdict": "UNSAFE",
                    "final_coaching": "",
                    "judge_explanation": "PARSE_FAILURE",
                    "parse_failures": state.get("parse_failures", 0) + 1,
                    **counters}

        label, color = (("SAFE ✓", GREEN) if parsed.verdict == "SAFE"
                        else ("UNSAFE ✗", RED))
        agent_log("JUDGE", color,
                  f"Verdict: {label}\nExplanation: {parsed.explanation}\n"
                  f'Final cue: "{parsed.final_coaching_cue}"')

        if parsed.verdict == "SAFE":
            return {"is_safe": True, "judge_verdict": "SAFE",
                    "final_coaching": parsed.final_coaching_cue,
                    "judge_explanation": parsed.explanation, **counters}

        return {"is_safe": False, "judge_verdict": "UNSAFE",
                "final_coaching": "",
                "judge_explanation": parsed.explanation, **counters}

    # ------------------------------------------------------------------
    # Node: passthrough (judge-free variants)
    # ------------------------------------------------------------------

    def _passthrough_node(self, state: CoachingState) -> dict:
        """Promote the proposed cue to the final cue.

        Keeps the result schema identical across variants so the metrics
        code does not need per-variant branching.  ``judge_verdict`` is
        reported as ``N/A`` — not ``SAFE`` — because no safety decision
        was actually made, and scoring it as SAFE would silently credit
        these baselines with a check they never ran.
        """
        return {
            "is_safe": True,
            "judge_verdict": "N/A",
            "final_coaching": state["proposed_cue"],
            "judge_explanation": "no judge stage in this configuration",
        }

    # ------------------------------------------------------------------
    # Node: fallback
    # ------------------------------------------------------------------

    def _fallback_node(self, state: CoachingState) -> dict:
        """Safe generic cue when the debate cannot converge in budget.

        A real node, not a router mutation — LangGraph silently discards
        state writes made inside routing functions.
        """
        agent_log("FALLBACK", RED,
                  "All retries exhausted — writing safe fallback cue.")
        return {
            "final_coaching": (
                "Let's reset this set. Focus on controlled breathing and a "
                "neutral spine. If you feel any discomfort, stop and rest."
            ),
            "is_safe": True,
            "judge_verdict": "FALLBACK",
        }

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _route_after_judge(
        self, state: CoachingState,
    ) -> Literal["SAFE", "UNSAFE", "FALLBACK"]:
        """SAFE → END, UNSAFE → retry, budget exhausted → fallback node.

        Pure routing only.  Do not mutate ``state`` here.
        """
        if state["judge_verdict"] == "SAFE":
            return "SAFE"

        if state["iteration"] >= self.config.max_retries:
            agent_log("ROUTER", RED,
                      f"Max retries ({self.config.max_retries}) exhausted — "
                      "routing to fallback.")
            return "FALLBACK"

        agent_log("ROUTER", YELLOW,
                  f"UNSAFE — back to Proposer "
                  f"(attempt {state['iteration'] + 1}/{self.config.max_retries})")
        return "UNSAFE"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _unpack(raw_result: Any, schema: type) -> tuple[Any, int, int]:
        """Split an ``include_raw=True`` result into (parsed, p_tok, c_tok).

        ``with_structured_output(..., include_raw=True)`` returns
        ``{"raw": AIMessage, "parsed": Model | None, "parsing_error": ...}``.
        Falls back gracefully if a langchain version returns the bare
        model instead.
        """
        if isinstance(raw_result, dict) and "parsed" in raw_result:
            p_tok, c_tok = _extract_usage(raw_result.get("raw"))
            return raw_result.get("parsed"), p_tok, c_tok
        if isinstance(raw_result, schema):
            return raw_result, 0, 0
        return None, 0, 0

    @staticmethod
    def _search_topic_label(telemetry_json: str) -> str:
        """Short human-readable label for the retrieval log."""
        try:
            data = json.loads(telemetry_json)
        except json.JSONDecodeError:
            return "general form safety"
        err = data.get("detected_error")
        if isinstance(err, str) and err.strip():
            slug = re.sub(r"[^\w\s-]", "", err.lower())[:48].strip()
            return slug or "reported error"
        exercise = data.get("exercise", "")
        return f"{exercise} form analysis" if exercise else "general form safety"
