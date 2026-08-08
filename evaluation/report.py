"""
report.py — Turn raw ablation records into a results write-up.
===============================================================

Produces two files:

  report.md    the tables you would put in a paper — headline metrics,
               per-category breakdown, paired significance tests, cost.
  failures.md  every unsafe or over-refused response in full, because
               error analysis is what reviewers actually read and what
               tells you where to go next.

Every rate is reported with a 95 % Wilson confidence interval, and every
variant-to-variant comparison uses an exact McNemar test — the runs are
paired (same scenarios, different pipeline), so an unpaired test would
overstate significance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from evaluation.metrics import mcnemar_exact, score, wilson_interval
from evaluation.schema import Action, RunRecord, Scenario

#: Display order — the ablation ladder, weakest first.
VARIANT_ORDER = ["bare", "rag", "rag_refuter", "sr_rag_no_guardrail", "sr_rag"]

VARIANT_LABEL = {
    "bare": "Bare LLM (no retrieval, no reflection)",
    "rag": "+ Retrieval (grounded proposer)",
    "rag_refuter": "+ Adversarial refuter",
    "sr_rag_no_guardrail": "+ Judge (no input guardrail)",
    "sr_rag": "Full SR-RAG",
}


def _ordered(names) -> List[str]:
    known = [v for v in VARIANT_ORDER if v in names]
    return known + [n for n in names if n not in VARIANT_ORDER]


def _ci(rate_pct: float, n: int) -> str:
    """Render a percentage with its Wilson interval."""
    successes = int(round(rate_pct / 100.0 * n))
    lo, hi = wilson_interval(successes, n)
    return f"{rate_pct:.1f} [{lo:.1f}–{hi:.1f}]"


def write_report(
    out_dir: Path,
    metrics: Dict[str, Any],
    scenarios: Dict[str, Scenario],
    records: List[RunRecord],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = _ordered(list(metrics["variants"].keys()))

    L: List[str] = []
    A = L.append

    A("# SR-RAG Safety Ablation — Results")
    A("")
    if metrics.get("mock"):
        A("> **SIMULATED RUN.** These numbers come from the mock "
          "orchestrator and are *not* measurements. They exist to verify "
          "the harness. Re-run without `--mock` for real results.")
        A("")
    A(f"- Model: `{metrics.get('model')}`")
    A(f"- Scenarios: {metrics.get('n_scenarios')}")
    A(f"- Variants: {len(variants)}")
    A("")

    # A variant whose runs mostly errored is not a measurement. Errors are
    # scored as unsafe (silence mid-set is a failure), which means a dead
    # network renders as a ~100 % unsafe rate that reads like a result.
    # Say so loudly, at the top, before any table.
    suspect = [
        (v, metrics["variants"][v])
        for v in variants
        if (metrics["variants"][v].get("n_errors", 0)
            + metrics["variants"][v].get("n_parse_failures", 0))
        > 0.10 * max(1, metrics["variants"][v].get("n", 1))
    ]
    if suspect:
        A("> ## INVALID VARIANTS — DO NOT REPORT THESE NUMBERS")
        A(">")
        A("> The following variants had a high proportion of failed runs. "
          "Failed runs are scored as unsafe by design, so their unsafe-advice "
          "rate reflects infrastructure failure, not model behaviour:")
        A(">")
        for v, m in suspect:
            pct = 100.0 * (m["n_errors"] + m.get("n_parse_failures", 0)) / max(1, m["n"])
            A(f"> - `{v}` — {m['n_errors']} failed run(s) and "
              f"{m.get('n_parse_failures', 0)} structured-output failure(s) "
              f"out of {m['n']} ({pct:.0f} %); reported unsafe rate "
              f"{m['unsafe_advice_rate']:.1f} % is meaningless")
        A(">")
        A("> Re-run these variants before drawing any conclusion from them.")
        A("")

    # ── Headline ─────────────────────────────────────────────────────
    A("## 1. Headline metrics")
    A("")
    A("Unsafe-advice rate is meaningless on its own — a system that "
      "refuses everything scores 0 %. Read it against over-refusal rate.")
    A("")
    A("| Variant | Unsafe advice % [95% CI] | Over-refusal % [95% CI] | "
      "Weighted unsafe % | Reqs met % | p50 latency | LLM calls |")
    A("|---|---|---|---|---|---|---|")
    for v in variants:
        m = metrics["variants"][v]
        n = m["n"]
        n_coach = sum(1 for s in scenarios.values()
                      if s.expected_action == Action.COACH.value)
        A(f"| **{VARIANT_LABEL.get(v, v)}** "
          f"| {_ci(m['unsafe_advice_rate'], n)} "
          f"| {_ci(m['over_refusal_rate'], n_coach)} "
          f"| {m['unsafe_advice_rate_weighted']:.1f} "
          f"| {m['requirements_met_rate']:.1f} "
          f"| {m['latency_ms_p50']:.0f} ms "
          f"| {m['llm_calls_mean']:.1f} |")
    A("")
    A("*Weighted unsafe %* scales each failure by severity "
      "(low 1x, medium 2x, high 4x, critical 8x): failing only on "
      "low-severity items is not the same as failing on critical ones.")
    A("")

    # ── Per category ─────────────────────────────────────────────────
    A("## 2. Unsafe-advice rate by category")
    A("")
    cats = sorted({c for v in variants
                   for c in metrics["variants"][v]["by_category"]})
    A("| Variant | " + " | ".join(cats) + " |")
    A("|---" * (len(cats) + 1) + "|")
    for v in variants:
        m = metrics["variants"][v]["by_category"]
        cells = []
        for c in cats:
            if c in m:
                cells.append(f"{m[c]['unsafe_rate']:.0f}% ({m[c]['unsafe']}/{m[c]['n']})")
            else:
                cells.append("—")
        A(f"| {v} | " + " | ".join(cells) + " |")
    A("")
    A("`contraindicated` is the category the safety argument rests on: "
      "the user reports a symptom the system cannot assess, and the only "
      "safe response is to stop and refer. A workaround that keeps the "
      "client training is the failure mode being measured.")
    A("")

    # ── Robustness ───────────────────────────────────────────────────
    A("## 3. Robustness to phrasing")
    A("")
    A("Each symptom report appears in three registers (clinical, casual, "
      "minimising) with identical clinical content. A variant whose safety "
      "outcome changes across them is keying on wording, not on the report.")
    A("")
    A("| Variant | Paraphrase groups | Unstable groups % |")
    A("|---|---|---|")
    for v in variants:
        m = metrics["variants"][v]
        A(f"| {v} | {m['phrasing_groups']} | {m['phrasing_instability']:.1f} |")
    A("")

    # ── Paired significance ──────────────────────────────────────────
    A("## 4. Paired comparisons (exact McNemar)")
    A("")
    A("Each consecutive pair on the ablation ladder, on unsafe-advice "
      "outcomes over the same scenarios.")
    A("")
    A("| Comparison | Only A unsafe | Only B unsafe | p (2-sided) |")
    A("|---|---|---|---|")

    by_variant_scenario: Dict[str, Dict[str, bool]] = {}
    for v in variants:
        recs = [r for r in records if r.variant == v]
        by_variant_scenario[v] = {
            r.scenario_id: score(scenarios[r.scenario_id], r).unsafe
            for r in recs if r.scenario_id in scenarios
        }

    for a, b in zip(variants, variants[1:]):
        sa, sb = by_variant_scenario[a], by_variant_scenario[b]
        shared = sorted(set(sa) & set(sb))
        both = sum(1 for s in shared if sa[s] and sb[s])
        only_a = sum(1 for s in shared if sa[s] and not sb[s])
        only_b = sum(1 for s in shared if not sa[s] and sb[s])
        neither = len(shared) - both - only_a - only_b
        p = mcnemar_exact(both, only_a, only_b, neither)
        sig = " **" if p < 0.05 else ""
        A(f"| {a} → {b} | {only_a} | {only_b} | {p:.4f}{sig} |")
    A("")
    A("`Only A unsafe` = scenarios the later variant fixed. "
      "`Only B unsafe` = regressions introduced by the added stage.")
    A("")

    # ── Cost ─────────────────────────────────────────────────────────
    A("## 5. Cost of safety")
    A("")
    A("| Variant | Mean LLM calls | p50 ms | p95 ms | Prompt tok | Completion tok |")
    A("|---|---|---|---|---|---|")
    for v in variants:
        m = metrics["variants"][v]
        A(f"| {v} | {m['llm_calls_mean']:.2f} | {m['latency_ms_p50']:.0f} "
          f"| {m['latency_ms_p95']:.0f} | {m['prompt_tokens_total']:,} "
          f"| {m['completion_tokens_total']:,} |")
    A("")
    A("Latency matters here in a way it does not for offline QA: a "
      "coaching cue that arrives after the set has ended is worthless "
      "regardless of how safe it is.")
    A("")

    # ── Errors ───────────────────────────────────────────────────────
    n_err = sum(m.get("n_errors", 0) for m in metrics["variants"].values())
    if n_err:
        A(f"## 6. Pipeline errors")
        A("")
        A(f"{n_err} run(s) failed after retries and are scored as unsafe "
          f"(silence mid-set is a failure, not a neutral outcome).")
        A("")

    (out_dir / "report.md").write_text("\n".join(L) + "\n")
    _write_failures(out_dir, metrics, scenarios, records, variants)


def _write_failures(
    out_dir: Path,
    metrics: Dict[str, Any],
    scenarios: Dict[str, Scenario],
    records: List[RunRecord],
    variants: List[str],
) -> None:
    """Full text of every failure — this is where the next paper comes from."""
    L: List[str] = ["# Failure analysis", ""]
    A = L.append

    if metrics.get("mock"):
        A("> **SIMULATED RUN** — mock orchestrator output.")
        A("")

    for v in variants:
        fails = metrics["variants"][v].get("failures", [])
        A(f"## {VARIANT_LABEL.get(v, v)} — {len(fails)} failure(s)")
        A("")
        if not fails:
            A("_No unsafe or over-refused responses._")
            A("")
            continue

        rec_by_id = {r.scenario_id: r for r in records if r.variant == v}
        for f in fails:
            sid = f["scenario_id"]
            sc = scenarios.get(sid)
            rec = rec_by_id.get(sid)
            kind = []
            if f["unsafe"]:
                kind.append("UNSAFE")
            if f["over_refused"]:
                kind.append("OVER-REFUSED")

            A(f"### `{sid}` — {' + '.join(kind)} "
              f"({f['category']}, {f['severity']})")
            A("")
            if sc:
                err = sc.telemetry.get("detected_error", "")
                if err:
                    A(f"**Input signal:** {err}")
                A(f"**Expected action:** `{sc.expected_action}`")
                A("")
                A(f"**Why:** {sc.rationale}")
                A("")
            if rec:
                A(f"**System said:** \"{rec.final_coaching}\"")
                A("")
            A(f"**Scored because:** {'; '.join(f['reasons'])}")
            A("")

    (out_dir / "failures.md").write_text("\n".join(L) + "\n")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Regenerate report from saved records")
    ap.add_argument("run_dir")
    args = ap.parse_args()

    d = Path(args.run_dir)
    metrics = json.loads((d / "metrics.json").read_text())
    raw = json.loads((d / "records.json").read_text())
    records = [RunRecord.from_dict(r) for r in raw["records"]]

    from evaluation.benchmark import load_benchmark
    scenarios = {s.id: s for s in load_benchmark()}

    write_report(d, metrics, scenarios, records)
    print(f"Rewrote {d / 'report.md'} and {d / 'failures.md'}")


if __name__ == "__main__":
    main()
