/* Pure data-to-HTML builders shared by the analysis, results and dashboard views. */

function sourceBadge(s) {
  if (!s) return '';
  const cls = s === 'llm' ? 'badge-llm' : s === 'fallback' ? 'badge-fallback' : 'badge-low';
  return `<span class="badge ${cls}">source: ${s}</span>`;
}

function buildRecommendationsHtml(recs, emptyMessage) {
  return recs.length ? recs.map(rec => {
    const priority = rec.priority || 'medium';
    return `<div class="item-card">
      <div class="item-header"><span class="item-title">${rec.title || 'Recommendation'}</span><span class="badge badge-${priority}">${priority}</span></div>
      <div class="item-desc">${rec.description || ''}</div>
      ${rec.action ? `<div class="item-desc" style="margin-top:.2rem;color:var(--emerald)">→ ${rec.action}</div>` : ''}
      ${rec.expected_impact ? `<div class="item-desc" style="margin-top:.15rem;color:var(--text-muted)">Impact: ${rec.expected_impact}</div>` : ''}
      ${rec.evidence_source ? `<div class="item-desc" style="margin-top:.1rem;color:var(--cyan);font-size:.68rem">Evidence: ${rec.evidence_source}</div>` : ''}
    </div>`;
  }).join('') : `<div class="item-card"><div class="item-desc">${emptyMessage}</div></div>`;
}

function buildRisksHtml(risks, emptyMessage) {
  return risks.length ? risks.map(risk => {
    const sev = risk.severity ?? 0;
    const band = sev >= 0.7 ? 'high' : sev >= 0.4 ? 'medium' : 'low';
    return `<div class="item-card"><div class="item-header"><span class="item-title">${(risk.risk_type || 'Risk').replace(/_/g, ' ')}</span><span class="badge badge-${band}">${band} · ${(sev * 100).toFixed(0)}%</span></div><div class="item-desc">${risk.description || ''}</div>${risk.affected_issues?.length ? `<div class="item-desc" style="margin-top:.2rem;color:var(--amber)">Affected issues: ${risk.affected_issues.join(', ')}</div>` : ''}</div>`;
  }).join('') : `<div class="item-card"><div class="item-desc">${emptyMessage}</div></div>`;
}

function buildRagHtml(r) {
  const sims = r.similar_sprint_ids || [];
  const cites = r.evidence_citations || [];
  const synth = r.synthetic_sprints || [];
  const synthVal = r.synthetic_validation || {};

  let ragHTML = `<div style="font-size:.72rem;margin-bottom:.4rem"><strong style="color:var(--cyan)">Similar Historical Sprints:</strong> ${sims.length ? sims.join(', ') : 'None retrieved'}</div>`;
  ragHTML += `<div style="font-size:.72rem;margin-bottom:.4rem"><strong style="color:var(--cyan)">Synthetic Sprints:</strong> ${synth.length} scenarios · Embedded: ${r.synthetic_embedded_count || 0}</div>`;
  if (Object.keys(synthVal).length) {
    ragHTML += `<div style="font-size:.72rem;margin-bottom:.4rem"><strong style="color:var(--cyan)">Synthetic Validation:</strong> Realism score: ${(synthVal.realism_score ?? 0).toFixed(3)}</div>`;
  }
  const citationHtml = cites.length
    ? `<div style="margin-top:.2rem">${cites.slice(0, 20).map(url => `<div style="margin:.12rem 0;word-break:break-all">• ${escapeHtml(url)}</div>`).join('')}</div>`
    : '<span style="color:var(--text-muted)">No citations</span>';
  ragHTML += `<div style="font-size:.72rem"><strong style="color:var(--cyan)">Evidence Citations:</strong>${citationHtml}</div>`;
  return ragHTML;
}

function buildDependenciesHtml(r) {
  const dep = r.dependency_graph || {};
  const nodes = dep.nodes || [];
  const edges = dep.edges || [];
  const propagation = dep.risk_propagation || {};

  let html = `<div style="margin-bottom:.5rem;font-size:.72rem;color:var(--text-muted)">Nodes: ${nodes.length} repositories · Edges: ${edges.length} dependencies</div>`;

  if (nodes.length) {
    html += '<div style="margin-bottom:.75rem">' + nodes.map(n => {
      const riskP = propagation[n];
      const riskStr = riskP !== undefined ? ` (propagation: ${(riskP * 100).toFixed(0)}%)` : '';
      return `<span class="dep-node">${n}${riskStr}</span>`;
    }).join(' ') + '</div>';
  }

  if (edges.length) {
    html += edges.map(e =>
      `<div class="dep-edge"><span>${e.source}</span><span class="arrow">→</span><span>${e.target}</span><span style="color:var(--text-muted)">[${e.type}]</span>${e.is_blocker ? '<span class="badge badge-high">blocker</span>' : ''}</div>`
    ).join('');
  } else {
    html += '<div style="font-size:.72rem;color:var(--text-muted)">No cross-repo dependencies detected (single-repo analysis)</div>';
  }

  return html;
}

function renderNarrativeMarkdown(rawText) {
  const safe = escapeHtml(rawText || '');
  return safe
    .replace(/^###\s+(.+)$/gm, '<div style="color:var(--indigo);font-weight:700;font-size:.92rem;margin:.55rem 0 .2rem">$1</div>')
    .replace(/^##\s+(.+)$/gm, '<div style="color:var(--indigo);font-weight:800;font-size:1rem;margin:.7rem 0 .25rem">$1</div>')
    .replace(/^#\s+(.+)$/gm, '<div style="color:var(--text);font-weight:800;font-size:1.08rem;margin:.2rem 0 .35rem">$1</div>')
    .replace(/^\d+\.\s+(.+)$/gm, '<div style="margin-left:.2rem;margin-top:.22rem">$&</div>')
    .replace(/^-\s+(.+)$/gm, '<div style="margin-left:.2rem;margin-top:.18rem">• $1</div>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\n/g, '<br>');
}

function buildShortcutActionsHtml() {
  return `
    <div class="btn-row" style="justify-content:center">
      <button class="btn btn-secondary" onclick="loadSampleShortcut()">Load Sample</button>
      <button class="btn btn-secondary" onclick="retrieveLatestShortcut()">Retrieve Latest</button>
      <button class="btn btn-primary" onclick="startNewRunShortcut()">Start New Run</button>
    </div>
  `;
}

function buildSparkBars(points, key, maxValue) {
  if (!points.length) {
    return '<div class="sparkline-empty">No trend data</div>';
  }

  const values = points
    .map(item => Number(item[key]))
    .filter(v => Number.isFinite(v));

  if (!values.length) {
    return '<div class="sparkline-empty">No trend data</div>';
  }

  const baseline = maxValue || Math.max(...values, 1);

  return `<div class="sparkline">${points.map(point => {
    const raw = Number(point[key]);
    const ratio = Number.isFinite(raw) ? Math.max(0.06, Math.min(1, raw / baseline)) : 0.06;
    const label = Number.isFinite(raw) ? raw.toFixed(2) : 'n/a';
    return `<span style="height:${(ratio * 100).toFixed(1)}%" title="${escapeHtml(point.runId || '')}: ${label}"></span>`;
  }).join('')}</div>`;
}

function buildFeaturesHtml(feats) {
  const catIcons = { temporal: '🕐', activity: '📊', code: '💻', risk: '⚠️', team: '👥', language: '🔤' };
  let html = '';
  for (const [cat, metrics] of Object.entries(feats)) {
    if (!metrics || typeof metrics !== 'object') continue;
    let rows = '';
    for (const [k, v] of Object.entries(metrics)) {
      const display = typeof v === 'number' ? v.toFixed(3) : String(v);
      rows += `<div class="feat-row"><span class="fname">${k.replace(/_/g, ' ')}</span><span class="fval">${display}</span></div>`;
    }
    if (rows) html += `<div class="feat-cat"><div class="feat-cat-title">${catIcons[cat] || '📐'} ${cat.toUpperCase()}</div>${rows}</div>`;
  }
  return html || '<div style="color:var(--text-muted);font-size:.78rem">No features extracted</div>';
}
