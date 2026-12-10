"""Headless (no UI/browser dependency) text rendering of a BenchmarkReport
-- blueprint §06 Week 4: "a headless report." Full research-UI rendering
(charts, the Compare screen) is Week 5 scope; this is the CLI/export-
friendly text form the gate check can run without a browser."""

from __future__ import annotations

from edgecore.reports.benchmark import ArmMetrics, BenchmarkReport

RESEARCH_GATE_NOTE = (
    "Research gate (blueprint): a positive paired block-bootstrap lower "
    "bound on (E - D) is required before claiming outperformance. "
    "Inconclusive or negative results must be reported as such, not "
    "omitted."
)


def _format_arm(arm: ArmMetrics) -> str:
    sharpe = f"{arm.net_sharpe:.3f}" if arm.net_sharpe is not None else "n/a (flat/no variance)"
    return (
        f"  {arm.name:<32} sharpe={sharpe:>20}  "
        f"turnover={arm.one_way_turnover:.4f}  "
        f"max_dd={arm.max_drawdown:.4f}  "
        f"cost_drag={arm.cost_drag:.4f}"
    )


def render_text_report(report: BenchmarkReport) -> str:
    lines = [
        "EdgeCore benchmark report",
        "=" * 60,
        f"train sessions: {len(report.split.train)}",
        f"tune sessions:  {len(report.split.tune)}",
        f"test sessions:  {len(report.split.test)} (all metrics below are over this window)",
        "",
        "Arms:",
    ]
    for arm in report.arms.values():
        lines.append(_format_arm(arm))

    weak = [
        arm.name
        for arm in report.arms.values()
        if arm.net_sharpe is None or arm.net_sharpe < 0
    ]
    lines.append("")
    lines.append(f"Weak/failed variants (no edge or no variance): {weak or 'none'}")

    comparison = report.primary_comparison
    lines.extend([
        "",
        "Primary comparison: E (adaptive hurdle) vs D (fixed hurdle)",
        f"  mean daily return diff: {comparison.mean_diff:.6f}",
        f"  95% CI: [{comparison.ci_lower:.6f}, {comparison.ci_upper:.6f}]",
        f"  block_length={comparison.block_length} n_resamples={comparison.n_resamples}",
        f"  positive lower bound (outperformance claimable): "
        f"{comparison.positive_lower_bound}",
        "",
        RESEARCH_GATE_NOTE,
    ])
    return "\n".join(lines)
