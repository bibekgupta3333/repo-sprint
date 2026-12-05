"""Pure multi-modal sprint health scoring used by the orchestrator's sprint_analyzer node."""

from __future__ import annotations

from typing import Any

from sprint_agents.guardrails import normalize_sprint_analysis


def _bucket(features: Any, name: str) -> dict:
    return features.get(name, {}) if isinstance(features, dict) else {}


def _key_signals(
    resolution_rate: float, merge_rate: float, dependency_risk: float, code_concentration: float
) -> list[str]:
    key_signals = []
    if resolution_rate < 0.5:
        key_signals.append("Issue closure rate is below 50%")
    if merge_rate < 0.5:
        key_signals.append("PR merge rate indicates review bottlenecks")
    if dependency_risk > 0.5:
        key_signals.append("Cross-repository dependency propagation risk is elevated")
    if code_concentration > 0.7:
        key_signals.append("Code changes are highly concentrated in few PRs")
    if not key_signals:
        key_signals.append("No acute execution bottlenecks detected in current sprint signals")
    return key_signals


def score_sprint_health(
    sprint_analysis: dict[str, Any] | None,
    features: Any,
    dependency_graph: Any,
) -> tuple[dict[str, Any], float]:
    """Blend LLM analysis with activity, code, team and dependency signals.

    Returns ``(analysis, raw_health_score)``: the normalised analysis dict with
    the composite scores, key signals and health status added, plus the
    unrounded health score (0-100).
    """
    analysis = normalize_sprint_analysis(sprint_analysis)
    activity = _bucket(features, "activity")
    code = _bucket(features, "code")
    team = _bucket(features, "team")
    dep = dependency_graph if isinstance(dependency_graph, dict) else {}

    completion = float(analysis.get("completion_probability", 50.0)) / 100.0
    confidence = float(analysis.get("confidence_score", 0.5))

    resolution_rate = float(activity.get("issue_resolution_rate", 0.0))
    merge_rate = float(activity.get("pr_merge_rate", 0.0))
    commit_frequency = float(activity.get("commit_frequency", 0.0))

    code_concentration = float(code.get("code_concentration", 0.0))
    quality_score = max(0.0, min(1.0, 1.0 - code_concentration))
    collaboration_score = max(0.0, min(1.0, float(team.get("author_participation", 0.0) * 3.0)))

    risk_propagation = (
        dep.get("risk_propagation", {}) if isinstance(dep.get("risk_propagation", {}), dict) else {}
    )
    dependency_risk = max(risk_propagation.values(), default=0.0) if risk_propagation else 0.0

    delivery_score = max(0.0, min(1.0, (resolution_rate + merge_rate) / 2.0))
    momentum_score = max(0.0, min(1.0, commit_frequency / 3.0))

    # Weighted synthesis across modalities.
    health_score = 100.0 * (
        0.28 * completion
        + 0.22 * delivery_score
        + 0.15 * momentum_score
        + 0.10 * quality_score
        + 0.10 * collaboration_score
        + 0.10 * confidence
        + 0.05 * (1.0 - min(1.0, dependency_risk))
    )
    health_score = max(0.0, min(100.0, health_score))

    analysis["health_score"] = round(health_score, 2)
    analysis["delivery_score"] = round(delivery_score * 100.0, 2)
    analysis["momentum_score"] = round(momentum_score * 100.0, 2)
    analysis["quality_score"] = round(quality_score * 100.0, 2)
    analysis["collaboration_score"] = round(collaboration_score * 100.0, 2)
    analysis["dependency_risk_score"] = round(float(dependency_risk) * 100.0, 2)
    analysis["key_signals"] = _key_signals(
        resolution_rate, merge_rate, dependency_risk, code_concentration
    )

    # NOTE: these 70/45 cutoffs differ from guardrails._health_status_from_score (55/35).
    if health_score >= 70:
        analysis["health_status"] = "on_track"
    elif health_score >= 45:
        analysis["health_status"] = "at_risk"
    else:
        analysis["health_status"] = "critical"

    return analysis, health_score
