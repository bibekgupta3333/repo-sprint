"""Pure prompt builders and LLM response parsers used by LLMInferenceTool.

Prompt text is load-bearing (it is what the model sees), so these strings must
stay byte-identical; tests pin them with golden snapshots.
"""

from __future__ import annotations

import json
from typing import Any

from sprint_agents.guardrails import normalize_sprint_analysis


def build_completion_prompt(
    features: dict[str, float],
    rag_context: dict | None,
) -> str:
    """Build structured prompt for completion prediction with RAG context."""
    metrics_str = json.dumps(features, indent=2)

    # Format RAG context — include full historical sprint details when available
    rag_parts = []
    if rag_context:
        for detail in rag_context.get("similar_sprint_details", [])[:8]:
            rag_parts.append(
                f"Sprint {detail.get('sprint_id', '?')} ({detail.get('repo', '')}) — "
                f"risk: {detail.get('risk_score', 0):.2f}, at-risk: {detail.get('is_at_risk', False)}\n"
                f"{detail.get('content', '')}"
            )
        evidence = rag_context.get("evidence_citations", [])
        if evidence:
            rag_parts.append("Evidence URLs: " + ", ".join(evidence[:10]))
        context_text = str(rag_context.get("context_text", "") or "").strip()
        if context_text:
            rag_parts.append("Retrieved context excerpt:\n" + context_text[:2000])

    rag_str = "\n---\n".join(rag_parts) if rag_parts else "No historical data available."

    return f"""Analyze this sprint and predict completion probability.

**Current Metrics:**
{metrics_str}

**Similar Historical Sprints (RAG Context):**
{rag_str}

Cite specific GitHub issues, PRs, or commits (by URL or number) when explaining your reasoning.
Your reasoning must include:
1) What historical patterns match the current sprint,
2) Which signals drive the probability up/down,
3) What would most improve the forecast.

Provide JSON response with:
{{
  "completion_probability": <0-100>,
  "health_status": "on_track|at_risk|critical",
  "confidence_score": <0-1>,
    "reasoning": "<detailed explanation citing evidence from similar sprints and metrics>"
}}
"""


def build_risk_analysis_prompt(
    features: dict[str, float],
    rag_context: dict | None,
) -> str:
    """Build prompt for risk identification."""
    metrics_str = json.dumps(features, indent=2)

    return f"""Identify risks in this sprint based on metrics:

**Metrics:**
{metrics_str}

Return JSON array of risks:
[
  {{
    "risk_type": "<type>",
    "severity": <0-1>,
    "description": "<details>",
    "affected_issues": [<issue_numbers>]
  }}
]

Rules:
- "affected_issues" must be an array of integers only.
- If no issue numbers are known, return an empty array [].
- Return only valid JSON. No markdown code blocks.
"""


def build_recommendation_prompt(
    risks: list[dict],
    rag_context: dict | None,
) -> str:
    """Build prompt for recommendation generation with evidence citations."""
    risks_str = json.dumps(risks, indent=2)

    # Build precedent block from RAG context
    precedent_parts = []
    if rag_context:
        for detail in rag_context.get("similar_sprint_details", [])[:8]:
            precedent_parts.append(
                f"Sprint {detail.get('sprint_id', '?')} — "
                f"risk: {detail.get('risk_score', 0):.2f}, at-risk: {detail.get('is_at_risk', False)}, "
                f"similarity: {detail.get('similarity', 0):.2f}\n"
                f"Context: {(detail.get('content', '') or '')[:260]}"
            )
        evidence = rag_context.get("evidence_citations", [])
        if evidence:
            precedent_parts.append("Evidence URLs: " + ", ".join(evidence[:12]))
        current_analysis = rag_context.get("current_analysis", {})
        if current_analysis:
            precedent_parts.append(
                "Current analysis snapshot: "
                + json.dumps(current_analysis, ensure_ascii=True)[:700]
            )

    precedent_str = (
        "\n".join(precedent_parts) if precedent_parts else "No precedent data available."
    )

    return f"""Generate interventions for these sprint risks.

**Identified Risks:**
{risks_str}

**Successful Precedents:**
{precedent_str}

IMPORTANT: Each recommendation MUST include an "evidence_source" field that cites
a specific GitHub issue, PR, commit URL, or historical sprint ID as evidence for why
this intervention is recommended. If no specific URL is available, cite the similar
sprint ID (e.g., "Based on sprint_003 which had similar risk patterns").

Generate 4-7 recommendations and prioritize by expected impact.
Each recommendation description should explain why the intervention is needed now,
what risk it addresses, and what success signal to watch after execution.

Return JSON array of recommendations:
[
  {{
    "title": "<action>",
        "description": "<detailed rationale and why-now context>",
    "priority": "high|medium|low",
        "expected_impact": "<what improves and expected KPI shift>",
        "action": "<specific next steps with ownership/timeline hints>",
    "evidence_source": "<GitHub URL or sprint reference>"
  }}
]

Return only valid JSON. No markdown code blocks.
"""


def parse_completion_response(response: str) -> dict[str, Any]:
    """Parse LLM completion prediction response."""
    try:
        # Extract JSON from response
        json_str = response[response.find("{") : response.rfind("}") + 1]
        parsed = json.loads(json_str)
        if not isinstance(parsed, dict):
            raise ValueError("Completion response must be a JSON object")
        return normalize_sprint_analysis(parsed)
    except (json.JSONDecodeError, ValueError):
        return normalize_sprint_analysis(
            {
                "completion_probability": 50,
                "health_status": "at_risk",
                "confidence_score": 0.3,
                "reasoning": f"Could not parse LLM response: {response[:100]}",
            }
        )


def parse_risk_response(response: str) -> dict[str, Any]:
    """Parse LLM risk analysis response."""
    try:
        cleaned = response.strip()
        if "```" in cleaned:
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()

        risks: list[dict[str, Any]] = []

        # Case 1: direct array
        if "[" in cleaned and "]" in cleaned:
            json_str = cleaned[cleaned.find("[") : cleaned.rfind("]") + 1]
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                risks = [r for r in parsed if isinstance(r, dict)]

        # Case 2: wrapped object, e.g. {"risks": [...]}
        if not risks and "{" in cleaned and "}" in cleaned:
            json_obj = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
            parsed_obj = json.loads(json_obj)
            if isinstance(parsed_obj, dict) and isinstance(parsed_obj.get("risks"), list):
                risks = [r for r in parsed_obj.get("risks", []) if isinstance(r, dict)]

        normalized: list[dict[str, Any]] = []
        for risk in risks:
            affected_raw = risk.get("affected_issues", [])
            affected_issues: list[int] = []

            if isinstance(affected_raw, list):
                for item in affected_raw:
                    if isinstance(item, int):
                        affected_issues.append(item)
                    elif isinstance(item, str):
                        digits = "".join(ch for ch in item if ch.isdigit())
                        if digits:
                            affected_issues.append(int(digits))

            severity_raw = risk.get("severity", 0.5)
            try:
                severity = float(severity_raw)
            except (TypeError, ValueError):
                severity = 0.5
            severity = max(0.0, min(1.0, severity))

            normalized.append(
                {
                    "risk_type": str(risk.get("risk_type", "delivery_risk")),
                    "severity": severity,
                    "description": str(
                        risk.get("description", "Risk identified from sprint signals")
                    ),
                    "affected_issues": affected_issues,
                }
            )

        return {"risks": normalized, "error": None}
    except (json.JSONDecodeError, ValueError):
        return {"risks": [], "error": f"Parse failed: {response[:100]}"}


def parse_recommendation_response(response: str) -> dict[str, Any]:
    """Parse LLM recommendation response."""
    try:
        cleaned = response.strip()

        # Handle markdown code fences
        if "```" in cleaned:
            cleaned = cleaned.replace("```json", "").replace("```", "").strip()

        # Case 1: direct array
        if "[" in cleaned and "]" in cleaned:
            json_str = cleaned[cleaned.find("[") : cleaned.rfind("]") + 1]
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                return {
                    "recommendations": [p for p in parsed if isinstance(p, dict)],
                    "error": None,
                }

        # Case 2: wrapped object, e.g. {"recommendations": [...]}
        if "{" in cleaned and "}" in cleaned:
            json_obj = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
            parsed_obj = json.loads(json_obj)
            if isinstance(parsed_obj, dict):
                recommendations = parsed_obj.get("recommendations", [])
                if isinstance(recommendations, list):
                    return {
                        "recommendations": [p for p in recommendations if isinstance(p, dict)],
                        "error": None,
                    }

        return {"recommendations": [], "error": "No valid JSON recommendations found"}
    except (json.JSONDecodeError, ValueError):
        return {"recommendations": [], "error": f"Parse failed: {response[:100]}"}
