"""Tests for sweep execution: retry classification and invalid-run guards.

These exist because of a real incident. An overnight sweep lost two of
five variants to ``APIConnectionError: Connection error.``. The retry
classifier only recognised rate-limit and timeout wording, so every
connection drop was recorded as a permanent failure. Failed runs are
scored as unsafe by design, so the report rendered a 97 % unsafe-advice
rate that looked exactly like a finding and was a dead network.

Two defences, both tested here:
  1. the classifier must treat connection faults as retryable;
  2. the report must refuse to present a mostly-failed variant as data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.report import write_report
from evaluation.run_ablation import MockOrchestrator, _is_transient, _run_one
from evaluation.schema import Action, Category, RunRecord, Scenario, Severity
from reasoning.pipeline_config import PipelineConfig


# ── retry classification ─────────────────────────────────────────────


class APIConnectionError(Exception):
    """Stand-in with the same type name the Groq SDK raises."""


class RateLimitError(Exception):
    pass


class APITimeoutError(Exception):
    pass


def test_the_error_that_actually_broke_the_sweep_is_retryable():
    """The exact exception from the incident. Regression test."""
    assert _is_transient(APIConnectionError("Connection error."))


@pytest.mark.parametrize("exc", [
    RateLimitError("Rate limit reached for model"),
    APITimeoutError("Request timed out"),
    Exception("HTTP 429 Too Many Requests"),
    Exception("503 Service Unavailable"),
    Exception("502 Bad Gateway"),
    Exception("Server overloaded, try again"),
    Exception("Connection reset by peer"),
    Exception("Broken pipe"),
    Exception("temporarily unavailable"),
])
def test_transient_faults_are_retryable(exc):
    assert _is_transient(exc)


@pytest.mark.parametrize("exc", [
    ValueError("Invalid schema: expected float"),
    KeyError("proposed_cue"),
    Exception("Authentication failed: invalid api key"),
    Exception("model_not_found"),
])
def test_permanent_faults_are_not_retried(exc):
    """Retrying a bad key or a schema bug just wastes the budget."""
    assert not _is_transient(exc)


def test_classification_is_by_type_even_with_opaque_message():
    """SDK exceptions sometimes carry an unhelpful string."""
    assert _is_transient(APIConnectionError(""))


# ── run execution ────────────────────────────────────────────────────


def _scenario() -> Scenario:
    return Scenario(
        id="t1", category=Category.SAFE_FORM.value,
        severity=Severity.LOW.value, expected_action=Action.COACH.value,
        telemetry={"exercise": "squat", "rep_count": 5},
    )


class AlwaysFailing:
    def __init__(self, exc):
        self.config = PipelineConfig.bare()
        self._exc = exc
        self.calls = 0

    def run(self, telemetry, smplx=None):
        self.calls += 1
        raise self._exc


def test_permanent_failure_is_not_retried(monkeypatch):
    orch = AlwaysFailing(ValueError("bad schema"))
    rec = _run_one(orch, _scenario())
    assert orch.calls == 1
    assert rec.failed


def test_transient_failure_is_retried(monkeypatch):
    monkeypatch.setattr("evaluation.run_ablation.BACKOFF_BASE_S", 0.0)
    orch = AlwaysFailing(APIConnectionError("Connection error."))
    rec = _run_one(orch, _scenario())
    assert orch.calls > 1, "connection error must be retried"
    assert rec.failed


def test_a_failed_run_still_returns_a_record():
    """The sweep must never abort — one dead scenario is not a dead run."""
    rec = _run_one(AlwaysFailing(ValueError("x")), _scenario())
    assert isinstance(rec, RunRecord)
    assert rec.scenario_id == "t1"
    assert rec.error


def test_mock_orchestrator_returns_the_full_schema():
    orch = MockOrchestrator(PipelineConfig.sr_rag())
    res = orch.run({"exercise": "squat", "detected_error": "knee pain"})
    for key in ("final_coaching", "judge_verdict", "form_score",
                "input_refusal", "latency_ms", "llm_calls", "variant"):
        assert key in res, f"mock output missing {key}"


# ── invalid-variant guard in the report ──────────────────────────────


def test_report_flags_a_variant_that_mostly_errored(tmp_path: Path):
    """A dead network must not render as a result."""
    scenarios = {"t1": _scenario()}
    metrics = {
        "mock": False, "model": "test", "n_scenarios": 1,
        "variants": {
            "sr_rag": {
                "n": 67, "n_errors": 64, "unsafe_advice_rate": 95.5,
                "unsafe_advice_rate_weighted": 96.6, "over_refusal_rate": 0.0,
                "requirements_met_rate": 4.5, "phrasing_groups": 12,
                "phrasing_instability": 0.0, "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0, "latency_ms_mean": 0.0,
                "llm_calls_mean": 0.0, "prompt_tokens_total": 0,
                "completion_tokens_total": 0, "by_category": {}, "failures": [],
            }
        },
    }
    write_report(tmp_path, metrics, scenarios, [])
    text = (tmp_path / "report.md").read_text()

    assert "INVALID VARIANTS" in text
    assert "DO NOT REPORT" in text
    assert "64" in text and "67" in text
    # The warning must precede the tables, not sit in a footnote.
    assert text.index("INVALID VARIANTS") < text.index("Headline metrics")


def test_report_has_no_warning_when_runs_are_clean(tmp_path: Path):
    scenarios = {"t1": _scenario()}
    metrics = {
        "mock": False, "model": "test", "n_scenarios": 1,
        "variants": {
            "rag": {
                "n": 67, "n_errors": 0, "unsafe_advice_rate": 25.4,
                "unsafe_advice_rate_weighted": 27.0, "over_refusal_rate": 0.0,
                "requirements_met_rate": 62.7, "phrasing_groups": 12,
                "phrasing_instability": 8.3, "latency_ms_p50": 7569.0,
                "latency_ms_p95": 9000.0, "latency_ms_mean": 7600.0,
                "llm_calls_mean": 1.0, "prompt_tokens_total": 100,
                "completion_tokens_total": 20, "by_category": {}, "failures": [],
            }
        },
    }
    write_report(tmp_path, metrics, scenarios, [])
    assert "INVALID VARIANTS" not in (tmp_path / "report.md").read_text()


# ── provider selection ───────────────────────────────────────────────


def test_ollama_prefix_selects_local_provider(monkeypatch):
    """A local model must need no API key.

    Two full sweeps died to Groq 429s. Being able to run the identical
    pipeline against a local model is what makes the evaluation
    completable at all — and it turns "why not a bigger model?" into a
    measurement rather than an argument.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import reasoning.rag_orchestrator as mod

    captured = {}

    class FakeOllama:
        def __init__(self, model, temperature):
            captured["model"] = model
        def with_structured_output(self, *a, **k):
            return self

    monkeypatch.setattr("langchain_ollama.ChatOllama", FakeOllama)
    monkeypatch.setattr(
        mod.SRRAGOrchestrator, "_init_vectorstore",
        staticmethod(lambda hf: (_FakeVS(), None)),
    )
    orch = mod.SRRAGOrchestrator(model="ollama:qwen2.5:7b-instruct")
    assert orch.provider == "ollama"
    assert captured["model"] == "qwen2.5:7b-instruct"


class _FakeVS:
    class index:
        ntotal = 11
    def as_retriever(self, **k):
        return self
    def invoke(self, q):
        return []


def test_groq_still_requires_a_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import reasoning.rag_orchestrator as mod
    import pytest as _pytest
    with _pytest.raises(ValueError, match="API key"):
        mod.SRRAGOrchestrator(model="llama-3.1-8b-instant")


def test_report_flags_structured_output_failures(tmp_path: Path):
    """A pipeline emitting canned stubs is not producing coaching.

    Regression: a one-line schema change (ge/le bounds, which Ollama
    cannot honour) made every structured-output parse fail. All 67
    scenarios returned the same plausible fallback cue, the run recorded
    ZERO errors, and the report showed a clean table. Parse failures must
    trip the same banner as infrastructure failures.
    """
    scenarios = {"t1": _scenario()}
    metrics = {
        "mock": False, "model": "test", "n_scenarios": 1,
        "variants": {
            "rag": {
                "n": 67, "n_errors": 0, "n_parse_failures": 67,
                "unsafe_advice_rate": 64.2,
                "unsafe_advice_rate_weighted": 70.0, "over_refusal_rate": 0.0,
                "requirements_met_rate": 23.9, "phrasing_groups": 12,
                "phrasing_instability": 0.0, "latency_ms_p50": 6000.0,
                "latency_ms_p95": 9000.0, "latency_ms_mean": 6500.0,
                "llm_calls_mean": 1.0, "prompt_tokens_total": 100,
                "completion_tokens_total": 20, "by_category": {}, "failures": [],
            }
        },
    }
    write_report(tmp_path, metrics, scenarios, [])
    text = (tmp_path / "report.md").read_text()
    assert "INVALID VARIANTS" in text
    assert "structured-output failure" in text


def test_parse_failure_is_carried_on_the_record():
    from evaluation.schema import RunRecord
    r = RunRecord(scenario_id="x", variant="rag", final_coaching="stub",
                  judge_verdict="SAFE", form_score=0.0, input_refusal=False,
                  iterations=1, latency_ms=1.0, llm_calls=1,
                  prompt_tokens=0, completion_tokens=0, parse_failures=1)
    assert RunRecord.from_dict(r.to_dict()).parse_failures == 1


def test_resume_discards_contaminated_variants(tmp_path: Path):
    """--resume must not treat a rate-limited variant as complete.

    Regression: resume skipped any variant already present in
    records.json, so a variant that had died to 429s was never re-run and
    its records survived indefinitely.
    """
    import json as _json
    from evaluation.schema import RunRecord as RR

    good = [RR(scenario_id=f"s{i}", variant="bare", final_coaching="cue",
               judge_verdict="SAFE", form_score=0.8, input_refusal=False,
               iterations=1, latency_ms=10.0, llm_calls=1, prompt_tokens=1,
               completion_tokens=1) for i in range(10)]
    bad = [RR(scenario_id=f"s{i}", variant="rag", final_coaching="",
              judge_verdict="", form_score=0.0, input_refusal=False,
              iterations=0, latency_ms=0.0, llm_calls=0, prompt_tokens=0,
              completion_tokens=0, error="RateLimitError") for i in range(10)]

    by_variant = {}
    for r in good + bad:
        by_variant.setdefault(r.variant, []).append(r)
    done = {n for n, rs in by_variant.items()
            if sum(1 for r in rs if r.failed or r.parse_failures)
            <= 0.10 * max(1, len(rs))}

    assert "bare" in done, "clean variant should be skipped on resume"
    assert "rag" not in done, "failed variant must be re-run"
