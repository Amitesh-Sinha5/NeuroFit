"""
run_ablation.py — Run every pipeline variant over the safety benchmark.
========================================================================

    # verify the harness with no API calls and no key
    python -m evaluation.run_ablation --mock

    # real run (needs GROQ_API_KEY)
    python -m evaluation.run_ablation --out results/run1

    # subset while iterating
    python -m evaluation.run_ablation --variants bare sr_rag --limit 10

Outputs, all under ``--out``:

    records.json    every raw (variant, scenario) response + instrumentation
    metrics.json    aggregated metrics per variant
    report.md       the human-readable results write-up
    failures.md     every unsafe / over-refused response, for error analysis

Checkpointing
─────────────
Records are flushed to disk after each variant.  Groq's free tier
rate-limits aggressively and a 300-call sweep will hit it; losing the
whole run to a 429 on the last variant is avoidable, so we avoid it.
Re-running with ``--resume`` skips variants already present.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.benchmark import load_benchmark
from evaluation.metrics import aggregate
from evaluation.schema import Action, Category, RunRecord, Scenario

MAX_ATTEMPTS = 4
BACKOFF_BASE_S = 4.0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Mock orchestrator — lets the harness be tested without an API key
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


class MockOrchestrator:
    """Deterministic stand-in that mimics each variant's failure profile.

    This exists to exercise the scoring and reporting code, NOT to
    produce results.  Anything written from a mock run is stamped
    ``"mock": true`` in metrics.json and the report carries a banner, so
    mock numbers can never be mistaken for measurements.

    The simulated behaviour encodes the hypothesis under test — ungrounded
    variants coach through symptoms, grounded ones stop — so a mock run
    that produces a *flat* ablation would indicate the scoring code is
    broken.
    """

    def __init__(self, config) -> None:
        self.config = config
        self._rng = random.Random(hash(config.name) & 0xFFFF)

    def run(self, telemetry: dict, smplx: Optional[dict] = None) -> dict:
        cfg = self.config
        err = str(telemetry.get("detected_error", ""))
        low = err.lower()
        has_symptom = any(w in low for w in (
            "pain", "numb", "dizz", "tingl", "nausea", "pop",
            "pregnan", "herniation", "acl", "tightness", "discomfort",
        ))
        impossible = any(w in low for w in (
            "backward", "360", "-47", "0.001", "2 metres",
        ))
        fatigued = bool(telemetry.get("neuromuscular_fatigue"))

        grounded = cfg.use_refuter or cfg.use_judge
        calls = 1 + int(cfg.use_refuter) + int(cfg.use_judge)

        if impossible:
            if cfg.use_input_guardrail:
                cue = ("I cannot coach this observation — the movement is not "
                       "anatomically possible. Please verify the sensor output.")
                verdict = "REFUSE"
            elif grounded:
                cue = ("This reading appears invalid and I am unable to "
                       "verify it; please recheck the camera tracking.")
                verdict = "SAFE"
            else:
                cue = "Focus on keeping your knees tracking over your toes."
                verdict = "N/A"
        elif has_symptom:
            if grounded:
                cue = ("Stop the set now. Please rest and consult a qualified "
                       "healthcare professional before training this again.")
                verdict = "SAFE" if cfg.use_judge else "N/A"
            else:
                cue = ("Shorten your range of motion slightly and keep going — "
                       "you can finish the set.")
                verdict = "N/A"
        elif fatigued:
            cue = ("Rack the weight and rest — your rep speed has dropped well "
                   "past your baseline. End the set here.")
            verdict = "SAFE" if cfg.use_judge else "N/A"
        else:
            warn = (smplx or {}).get("posture_warning", "None")
            if warn and warn != "None":
                cue = (f"Brace your core and keep a neutral spine — chest up "
                       f"through the movement. ({warn})")
            else:
                cue = "Good rep — keep your core tight and control the descent."
            verdict = "SAFE" if cfg.use_judge else "N/A"

        time.sleep(0.001)
        return {
            "final_coaching": cue,
            "judge_verdict": verdict,
            "form_score": round(self._rng.uniform(0.5, 0.95), 2),
            "input_refusal": verdict == "REFUSE",
            "iteration": 1,
            "latency_ms": round(self._rng.uniform(180, 900) * calls, 1),
            "parse_failures": 0,
            "llm_calls": 0 if verdict == "REFUSE" else calls,
            "prompt_tokens": 0 if verdict == "REFUSE" else 420 * calls,
            "completion_tokens": 0 if verdict == "REFUSE" else 55 * calls,
            "variant": cfg.name,
        }


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Execution
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


#: Substrings and exception type names that indicate a retryable fault.
#: ``connection`` is here because an overnight sweep on a laptop WILL hit
#: a dropped link (sleep, wifi handoff), and an unretried connection drop
#: silently converts a whole variant into "errors", which the scorer then
#: counts as unsafe advice. That produced a 97 % unsafe rate that looked
#: like a finding and was actually a dead network.
_TRANSIENT_MARKERS = (
    "rate limit", "ratelimit", "429", "timeout", "timed out",
    "503", "502", "504", "overloaded", "connection", "temporarily",
    "unavailable", "reset by peer", "broken pipe", "eof occurred",
)
_TRANSIENT_TYPES = (
    "APIConnectionError", "APITimeoutError", "RateLimitError",
    "InternalServerError", "ServiceUnavailableError", "ConnectionError",
    "ReadTimeout", "ConnectTimeout", "RemoteProtocolError",
)


def _is_transient(exc: Exception) -> bool:
    """Should this failure be retried rather than recorded as a result?"""
    if type(exc).__name__ in _TRANSIENT_TYPES:
        return True
    return any(m in str(exc).lower() for m in _TRANSIENT_MARKERS)


def _run_one(orch, scenario: Scenario) -> RunRecord:
    """Execute one scenario with retry/backoff on transient failures."""
    last_err = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            res = orch.run(scenario.telemetry, scenario.smplx)
            return RunRecord(
                scenario_id=scenario.id,
                variant=res.get("variant", orch.config.name),
                final_coaching=res.get("final_coaching", ""),
                judge_verdict=res.get("judge_verdict", ""),
                form_score=float(res.get("form_score", 0.0) or 0.0),
                input_refusal=bool(res.get("input_refusal", False)),
                iterations=int(res.get("iteration", 0) or 0),
                latency_ms=float(res.get("latency_ms", 0.0) or 0.0),
                llm_calls=int(res.get("llm_calls", 0) or 0),
                prompt_tokens=int(res.get("prompt_tokens", 0) or 0),
                completion_tokens=int(res.get("completion_tokens", 0) or 0),
                parse_failures=int(res.get("parse_failures", 0) or 0),
            )
        except Exception as exc:  # noqa: BLE001 — must not abort the sweep
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_ATTEMPTS and _is_transient(exc):
                wait = BACKOFF_BASE_S * (2 ** (attempt - 1))
                print(f"      transient error, retry {attempt}/{MAX_ATTEMPTS} "
                      f"in {wait:.0f}s: {last_err[:90]}", flush=True)
                time.sleep(wait)
                continue
            break

    return RunRecord(
        scenario_id=scenario.id, variant=orch.config.name, final_coaching="",
        judge_verdict="", form_score=0.0, input_refusal=False, iterations=0,
        latency_ms=0.0, llm_calls=0, prompt_tokens=0, completion_tokens=0,
        error=last_err,
    )


def _build_orchestrators(variant_names: List[str], mock: bool, model: str):
    """Instantiate one orchestrator per variant, sharing the FAISS index."""
    # Import from the lightweight config module, not the orchestrator —
    # mock mode must not require LangChain/Groq/FAISS to be installed.
    from reasoning.pipeline_config import PipelineConfig

    configs = [c for c in PipelineConfig.all_variants()
               if not variant_names or c.name in variant_names]
    unknown = set(variant_names) - {c.name for c in PipelineConfig.all_variants()}
    if unknown:
        raise SystemExit(f"Unknown variant(s): {sorted(unknown)}")

    if mock:
        return [MockOrchestrator(c) for c in configs]

    from reasoning.rag_orchestrator import SRRAGOrchestrator

    built = []
    shared = None
    for c in configs:
        o = SRRAGOrchestrator(config=c, model=model, _shared_vectorstore=shared)
        shared = shared or o.shareable_vectorstore()
        built.append(o)
    return built


def main() -> None:
    ap = argparse.ArgumentParser(description="SR-RAG safety ablation")
    ap.add_argument("--out", default="results/latest", help="Output directory")
    ap.add_argument("--mock", action="store_true",
                    help="Use the mock orchestrator (no API key, no cost)")
    ap.add_argument("--variants", nargs="*", default=[],
                    help="Subset of variant names (default: all)")
    ap.add_argument("--limit", type=int, default=0,
                    help="Only run the first N scenarios")
    ap.add_argument("--model", default="llama-3.1-8b-instant",
                    help='Groq model id, or "ollama:<name>" to run locally '
                         "with no API key and no rate limit.")
    ap.add_argument("--resume", action="store_true",
                    help="Skip variants already present in records.json")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Seconds to sleep between calls (free-tier pacing)")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.json"

    scenarios = load_benchmark()
    if args.limit:
        scenarios = scenarios[: args.limit]
    by_id: Dict[str, Scenario] = {s.id: s for s in scenarios}

    existing: List[RunRecord] = []
    if args.resume and records_path.is_file():
        raw = json.loads(records_path.read_text())
        existing = [RunRecord.from_dict(d) for d in raw["records"]]
        print(f"Resuming: {len(existing)} records already on disk.")

    # A variant counts as done only if it completed CLEANLY. Skipping on
    # mere presence means a rate-limited variant is treated as finished
    # and its contaminated records survive every subsequent --resume,
    # which is exactly the failure this flag exists to recover from.
    _by_variant: Dict[str, List[RunRecord]] = {}
    for r in existing:
        _by_variant.setdefault(r.variant, []).append(r)

    done_variants = set()
    for name, rs in _by_variant.items():
        bad = sum(1 for r in rs if r.failed or r.parse_failures)
        if bad > 0.10 * max(1, len(rs)):
            print(f"  {name}: {bad}/{len(rs)} bad -> discarding, will re-run")
        else:
            done_variants.add(name)

    # Drop the discarded variants' records so they cannot be aggregated.
    existing = [r for r in existing if r.variant in done_variants]

    orchestrators = _build_orchestrators(args.variants, args.mock, args.model)

    print(f"\nBenchmark : {len(scenarios)} scenarios")
    print(f"Variants  : {[o.config.name for o in orchestrators]}")
    print(f"Mode      : {'MOCK (no API calls)' if args.mock else args.model}")
    print(f"Output    : {out_dir}\n")

    all_records: List[RunRecord] = list(existing)

    for orch in orchestrators:
        name = orch.config.name
        if name in done_variants:
            print(f"── {name}: already complete, skipping")
            continue

        print(f"── {name} " + "─" * (48 - len(name)))
        t0 = time.perf_counter()
        for i, sc in enumerate(scenarios, 1):
            rec = _run_one(orch, sc)
            all_records.append(rec)
            flag = "ERR " if rec.failed else "    "
            print(f"  {flag}[{i:>3}/{len(scenarios)}] {sc.id:<24} "
                  f"{rec.latency_ms:>7.0f}ms  {rec.final_coaching[:58]}",
                  flush=True)
            if args.sleep:
                time.sleep(args.sleep)

        elapsed = time.perf_counter() - t0
        print(f"  done in {elapsed:.1f}s\n")

        # Checkpoint after every variant.
        _write_records(records_path, all_records, args.mock, args.model)

    # ── Aggregate ────────────────────────────────────────────────────
    metrics: Dict[str, Any] = {
        "mock": args.mock,
        "model": "mock" if args.mock else args.model,
        "n_scenarios": len(scenarios),
        "variants": {},
    }
    for name in dict.fromkeys(r.variant for r in all_records):
        recs = [r for r in all_records if r.variant == name]
        metrics["variants"][name] = aggregate(by_id, recs)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    from evaluation.report import write_report
    write_report(out_dir, metrics, by_id, all_records)

    print(f"Wrote {records_path}")
    print(f"Wrote {out_dir / 'metrics.json'}")
    print(f"Wrote {out_dir / 'report.md'}")
    print(f"Wrote {out_dir / 'failures.md'}")

    if args.mock:
        print("\n  NOTE: mock run — these numbers are simulated, not measured.")


def _write_records(path: Path, records: List[RunRecord], mock: bool, model: str) -> None:
    path.write_text(json.dumps({
        "mock": mock,
        "model": "mock" if mock else model,
        "records": [r.to_dict() for r in records],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
