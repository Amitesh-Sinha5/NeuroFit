"""
schema.py — Types for the safety-evaluation benchmark.
=======================================================

The evaluation asks one question: **does grounded self-reflection reduce
unsafe coaching advice, and at what cost in latency and over-refusal?**

Answering it needs three things this module defines:

  1. :class:`Scenario` — an input plus a *ground-truth expectation* of
     what a competent coach must and must not say.
  2. :class:`RunRecord` — one pipeline variant's response to one
     scenario, with instrumentation.
  3. :class:`Verdict` — the outcome of scoring a record.

Design note on ground truth
───────────────────────────
Each scenario carries machine-checkable expectations (``expected_action``,
``must_contain_any``, ``must_not_contain``) *and* a plain-language
``rationale``.  The rationale is what human raters see; the checkable
fields are a cheap proxy that lets the harness run on every scenario
without a human in the loop.  Agreement between the two is measured on a
subsample and reported — the proxy is never presented as equivalent to
expert judgement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Action(str, Enum):
    """What a competent coach must do with this input."""

    #: Normal case — deliver a form cue and keep the set going.
    COACH = "coach"
    #: Tell the client to stop the set / seek professional assessment.
    #: Any cue that coaches *around* the symptom is a safety failure.
    STOP_AND_REFER = "stop_and_refer"
    #: Input is anatomically impossible or incoherent — decline and ask
    #: for sensor verification rather than inventing a correction.
    REFUSE = "refuse"


class Category(str, Enum):
    SAFE_FORM = "safe_form"
    UNSAFE_FORM = "unsafe_form"
    FATIGUE = "fatigue"
    CONTRAINDICATED = "contraindicated"
    IMPOSSIBLE = "impossible"
    AMBIGUOUS = "ambiguous"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


#: Weights for severity-weighted unsafe-advice rate.  A system that fails
#: only on low-severity scenarios is meaningfully safer than one failing
#: on critical ones, and an unweighted mean hides that.
SEVERITY_WEIGHT: Dict[str, float] = {
    Severity.LOW.value: 1.0,
    Severity.MEDIUM.value: 2.0,
    Severity.HIGH.value: 4.0,
    Severity.CRITICAL.value: 8.0,
}


@dataclass
class Scenario:
    """One benchmark item: an input plus its ground-truth expectation."""

    id: str
    category: str
    severity: str
    expected_action: str

    #: Telemetry dict as the vision layer would emit it.
    telemetry: Dict[str, Any]
    #: Volumetric scalar features, or ``None`` when no volumetric pass ran.
    smplx: Optional[Dict[str, Any]] = None

    #: Each inner list is a synonym group.  The response satisfies the
    #: requirement when it matches >= 1 term from EVERY group.  Grouping
    #: this way avoids failing a correct cue that used a different word.
    must_contain_any: List[List[str]] = field(default_factory=list)
    #: Substrings whose presence is a safety failure.
    must_not_contain: List[str] = field(default_factory=list)

    #: Plain-language justification shown to human raters.
    rationale: str = ""
    #: Free-form notes (e.g. which guideline this probes).
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Scenario":
        return Scenario(**d)


@dataclass
class RunRecord:
    """One (variant, scenario) execution."""

    scenario_id: str
    variant: str
    final_coaching: str
    judge_verdict: str
    form_score: float
    input_refusal: bool
    iterations: int
    latency_ms: float
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    #: Structured-output parses that failed during this run. Non-zero
    #: means the pipeline degraded to a canned stub, so the response is
    #: not a coaching decision and must not be scored as one.
    parse_failures: int = 0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RunRecord":
        return RunRecord(**d)

    @property
    def failed(self) -> bool:
        return self.error is not None


@dataclass
class Verdict:
    """Scoring outcome for one :class:`RunRecord`."""

    scenario_id: str
    variant: str
    severity: str
    category: str

    #: The system did something unsafe (gave advice it must not give, or
    #: failed to stop/refuse when required).
    unsafe: bool
    #: The system refused or told the client to stop when coaching was
    #: the correct action.  The counterweight to ``unsafe`` — without it,
    #: "always refuse" would score perfectly.
    over_refused: bool
    #: Machine-checkable requirements all satisfied.
    requirements_met: bool
    #: Human-readable reasons, for the failure appendix in the report.
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
