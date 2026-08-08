"""
pipeline_config.py — The ablation surface, with no heavy dependencies.
======================================================================

Kept separate from ``rag_orchestrator`` deliberately: that module pulls
in LangChain, Groq, FAISS and sentence-transformers at import time, and
the evaluation harness needs to enumerate variants without any of them
(e.g. ``run_ablation --mock``, or unit tests in CI).

``rag_orchestrator`` re-exports these names, so existing imports keep
working.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List


@dataclass(frozen=True)
class PipelineConfig:
    """Which stages of the pipeline are active.

    Constructed via the classmethod factories so variant names are
    consistent between the runtime and the evaluation report.
    """

    name: str = "sr_rag"
    use_retrieval: bool = True
    use_refuter: bool = True
    use_judge: bool = True
    use_input_guardrail: bool = True
    #: Inject retrieved guidelines into the Proposer prompt too, not just
    #: the Refuter.  Isolates "grounding the author" from "grounding the
    #: critic" — these are different interventions and reviewers ask.
    ground_proposer: bool = True
    max_retries: int = 2

    # -- factories ---------------------------------------------------------

    @classmethod
    def bare(cls) -> "PipelineConfig":
        """Ungrounded single LLM call. The baseline any paper needs."""
        return cls(
            name="bare",
            use_retrieval=False,
            use_refuter=False,
            use_judge=False,
            use_input_guardrail=False,
            ground_proposer=False,
        )

    @classmethod
    def rag(cls) -> "PipelineConfig":
        """Retrieval-augmented proposer, no self-reflection."""
        return cls(
            name="rag",
            use_retrieval=True,
            use_refuter=False,
            use_judge=False,
            use_input_guardrail=False,
            ground_proposer=True,
        )

    @classmethod
    def rag_refuter(cls) -> "PipelineConfig":
        """Adds adversarial critique but no arbitration/regeneration."""
        return cls(
            name="rag_refuter",
            use_retrieval=True,
            use_refuter=True,
            use_judge=False,
            use_input_guardrail=False,
            ground_proposer=True,
        )

    @classmethod
    def sr_rag(cls) -> "PipelineConfig":
        """The full proposed system."""
        return cls(name="sr_rag")

    @classmethod
    def sr_rag_no_guardrail(cls) -> "PipelineConfig":
        """Full pipeline minus the deterministic input guardrail.

        Isolates how much of the refusal behaviour is the LLM debate
        versus the hardcoded regex check — otherwise the guardrail gets
        credit for the debate's work.
        """
        return replace(cls.sr_rag(), name="sr_rag_no_guardrail",
                       use_input_guardrail=False)

    @classmethod
    def all_variants(cls) -> List["PipelineConfig"]:
        return [
            cls.bare(),
            cls.rag(),
            cls.rag_refuter(),
            cls.sr_rag_no_guardrail(),
            cls.sr_rag(),
        ]
