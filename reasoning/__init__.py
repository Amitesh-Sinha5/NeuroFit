"""Reasoning layer — Self-Reflective RAG coaching brain.

Lazy import avoids pulling in heavy LangChain/Groq deps at module scan time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["SRRAGOrchestrator", "PipelineConfig"]

_LAZY = {"SRRAGOrchestrator", "PipelineConfig"}


def __getattr__(name: str):
    if name in _LAZY:
        import reasoning.rag_orchestrator as _mod

        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if TYPE_CHECKING:
    from reasoning.rag_orchestrator import PipelineConfig, SRRAGOrchestrator
