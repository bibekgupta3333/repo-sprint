/* Pure, stateless helpers: formatting, escaping, maths and data shaping. */

function escapeHtml(value) {
  return String(value || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatRelativeTime(isoTime) {
  if (!isoTime) return 'unknown';
  const target = new Date(isoTime);
  if (Number.isNaN(target.getTime())) return isoTime;

  const diffMs = Date.now() - target.getTime();
  const diffMin = Math.floor(diffMs / 60000);
  if (diffMin < 1) return 'just now';
  if (diffMin < 60) return `${diffMin}m ago`;

  const diffHr = Math.floor(diffMin / 60);
  if (diffHr < 24) return `${diffHr}h ago`;

  const diffDay = Math.floor(diffHr / 24);
  if (diffDay < 30) return `${diffDay}d ago`;

  return target.toLocaleDateString();
}

function asNumber(value, fallback = 0) {
  const num = Number(value);
  return Number.isFinite(num) ? num : fallback;
}

function safeJsonParse(raw, fallback) {
  if (!raw) return fallback;
  try {
    return JSON.parse(raw);
  } catch (_) {
    return fallback;
  }
}

function normalizeFilterModel(model = {}) {
  return {
    organization: typeof model.organization === 'string' ? model.organization : '',
    dateRange: typeof model.dateRange === 'string' ? model.dateRange : 'all',
    riskThreshold: typeof model.riskThreshold === 'string' ? model.riskThreshold : 'all',
    sourceMode: typeof model.sourceMode === 'string' ? model.sourceMode : 'all',
  };
}

function stableHash(value) {
  const text = String(value || '');
  let hash = 0;
  for (let i = 0; i < text.length; i++) {
    hash = ((hash << 5) - hash) + text.charCodeAt(i);
    hash |= 0;
  }
  return Math.abs(hash).toString(16).padStart(8, '0');
}

function computeSourceReliabilityScore(sourceBreakdown = {}) {
  const keys = ['analysis', 'risk', 'recommendation'];
  const samples = [];
  keys.forEach(key => {
    const source = String(sourceBreakdown?.[key] || '').trim().toLowerCase();
    if (!source) return;
    samples.push(SOURCE_RELIABILITY_SCORES[source] ?? 0.5);
  });

  if (!samples.length) return NaN;
  const average = samples.reduce((acc, value) => acc + value, 0) / samples.length;
  return average * 100;
}

function mean(values) {
  if (!Array.isArray(values) || !values.length) return NaN;
  const valid = values.filter(v => Number.isFinite(v));
  if (!valid.length) return NaN;
  return valid.reduce((acc, value) => acc + value, 0) / valid.length;
}

function stddev(values) {
  if (!Array.isArray(values) || values.length < 2) return NaN;
  const valid = values.filter(v => Number.isFinite(v));
  if (valid.length < 2) return NaN;
  const avg = mean(valid);
  const variance = valid.reduce((acc, value) => acc + ((value - avg) ** 2), 0) / valid.length;
  return Math.sqrt(variance);
}

function dateRangeDaysFromValue(value) {
  if (!value || value === 'all') return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : null;
}

function normalizeTagList(rawTags) {
  const seen = new Set();
  const tags = [];
  rawTags.forEach(tag => {
    const normalized = String(tag || '').trim();
    if (!normalized) return;
    const key = normalized.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    tags.push(normalized);
  });
  return tags;
}

function formatRiskBand(score) {
  const value = asNumber(score, 0);
  if (value >= 0.7) return 'high';
  if (value >= 0.4) return 'medium';
  return 'low';
}

function formatSignedNumber(value, digits = 2) {
  if (!Number.isFinite(value)) return '—';
  const abs = Math.abs(value).toFixed(digits);
  return `${value >= 0 ? '+' : '-'}${abs}`;
}

function colorClass(v) { return v >= 70 ? 'green' : v >= 45 ? 'amber' : 'red'; }

function statusLabel(s) {
  return { on_track: 'On Track', at_risk: 'At Risk', critical: 'Critical' }[s] || s || 'Unknown';
}

function parseIngestionRepos(rawRepos) {
  const values = String(rawRepos || '')
    .split(/[\n,]/)
    .map(value => value.trim())
    .filter(Boolean);

  const deduped = [];
  const seen = new Set();

  values.forEach(repo => {
    const key = repo.toLowerCase();
    if (seen.has(key)) return;
    seen.add(key);
    deduped.push(repo);
  });

  return deduped;
}

function isTypingTarget(target) {
  if (!target) return false;
  if (target.isContentEditable) return true;
  const tag = (target.tagName || '').toLowerCase();
  return ['input', 'textarea', 'select', 'button'].includes(tag);
}

/** Apply the saved-view date/risk/source filters to an organization's run list. */
function filterOrgRuns(selectedOrgRuns, filters) {
  let runs = Array.isArray(selectedOrgRuns) ? [...selectedOrgRuns] : [];

  const days = dateRangeDaysFromValue(filters.dateRange);
  if (days !== null) {
    const cutoff = Date.now() - (days * 24 * 60 * 60 * 1000);
    runs = runs.filter(run => {
      const ts = new Date(run.created_at || '').getTime();
      return Number.isFinite(ts) && ts >= cutoff;
    });
  }

  if (filters.riskThreshold !== 'all') {
    const threshold = Number(filters.riskThreshold);
    if (Number.isFinite(threshold)) {
      runs = runs.filter(run => asNumber(run.summary?.risk_count, 0) >= threshold);
    }
  }

  if (filters.sourceMode !== 'all') {
    const selectedSource = String(filters.sourceMode || '').toLowerCase();
    runs = runs.filter(run => String(run.source || '').toLowerCase() === selectedSource);
  }

  return runs;
}

function computeTimelineEvents(runs) {
  const events = [];
  for (let i = 1; i < runs.length; i++) {
    const prev = runs[i - 1]?.summary || {};
    const curr = runs[i]?.summary || {};

    if (typeof prev.health_score === 'number' && typeof curr.health_score === 'number') {
      const deltaHealth = curr.health_score - prev.health_score;
      if (deltaHealth <= -10) {
        events.push({
          id: `critical-drift-${i}`,
          index: i,
          severity: 'high',
          title: 'Critical health drift',
          message: `Health dropped ${Math.abs(deltaHealth).toFixed(1)} points vs previous run.`,
        });
      }
    }

    if (typeof prev.risk_count === 'number' && typeof curr.risk_count === 'number') {
      const deltaRisk = curr.risk_count - prev.risk_count;
      if (deltaRisk >= 2) {
        events.push({
          id: `risk-spike-${i}`,
          index: i,
          severity: deltaRisk >= 4 ? 'high' : 'medium',
          title: 'Risk spike',
          message: `Risk count increased by ${deltaRisk} since the previous run.`,
        });
      }
    }

    if (prev.health_status && curr.health_status && prev.health_status !== curr.health_status) {
      events.push({
        id: `status-shift-${i}`,
        index: i,
        severity: 'low',
        title: 'Health status changed',
        message: `${prev.health_status} → ${curr.health_status}.`,
      });
    }
  }
  return events;
}

function flattenFeatureMetrics(resultPayload) {
  const rows = [];
  const features = resultPayload?.features || {};

  Object.entries(features).forEach(([category, metrics]) => {
    if (!metrics || typeof metrics !== 'object') return;
    Object.entries(metrics).forEach(([metric, rawValue]) => {
      const value = Number(rawValue);
      if (!Number.isFinite(value)) return;
      rows.push({
        key: `${category}.${metric}`,
        category,
        metric,
        metricLabel: metric.replace(/_/g, ' '),
        value,
      });
    });
  });

  return rows;
}

function sortDrilldownRows(rows, drilldown) {
  const sortKey = drilldown.sortKey || DRILLDOWN_DEFAULT_SORT.key;
  const sortDir = drilldown.sortDir || DRILLDOWN_DEFAULT_SORT.direction;
  const direction = sortDir === 'asc' ? 1 : -1;

  const normalizeNumeric = value => {
    if (Number.isFinite(value)) return value;
    return sortDir === 'asc' ? Number.POSITIVE_INFINITY : Number.NEGATIVE_INFINITY;
  };

  return [...rows].sort((a, b) => {
    if (sortKey === 'category') {
      return direction * String(a.category).localeCompare(String(b.category));
    }

    if (sortKey === 'metric') {
      return direction * String(a.metricLabel).localeCompare(String(b.metricLabel));
    }

    if (sortKey === 'value') {
      return direction * (normalizeNumeric(a.value) - normalizeNumeric(b.value));
    }

    if (sortKey === 'delta') {
      return direction * (normalizeNumeric(a.delta) - normalizeNumeric(b.delta));
    }

    return direction * (normalizeNumeric(a.zDelta) - normalizeNumeric(b.zDelta));
  });
}

function sortIndicator(drilldown, key) {
  if (drilldown.sortKey !== key) return '↕';
  return drilldown.sortDir === 'asc' ? '↑' : '↓';
}

function buildMarkdownExport(payload) {
  const result = payload.result || {};
  const analysis = result.sprint_analysis || {};
  const risks = Array.isArray(result.identified_risks) ? result.identified_risks : [];
  const recs = Array.isArray(result.recommendations) ? result.recommendations : [];
  const citations = Array.isArray(result.evidence_citations) ? result.evidence_citations : [];

  const metricsRows = [
    ['Health Score', asNumber(analysis.health_score, 0).toFixed(1)],
    ['Health Status', analysis.health_status || 'unknown'],
    ['Completion Probability', `${asNumber(analysis.completion_probability, 0).toFixed(0)}%`],
    ['Delivery Score', asNumber(analysis.delivery_score, 0).toFixed(1)],
    ['Momentum Score', asNumber(analysis.momentum_score, 0).toFixed(1)],
    ['Quality Score', asNumber(analysis.quality_score, 0).toFixed(1)],
    ['Collaboration Score', asNumber(analysis.collaboration_score, 0).toFixed(1)],
    ['Dependency Risk Score', asNumber(analysis.dependency_risk_score, 0).toFixed(1)],
  ];

  const riskLines = risks.length
    ? risks.slice(0, 12).map(item => `- **${(item.risk_type || 'risk').replace(/_/g, ' ')}** (${formatRiskBand(item.severity)}): ${item.description || ''}`)
    : ['- No risks identified'];

  const recLines = recs.length
    ? recs.slice(0, 12).map(item => `- **${item.title || 'Recommendation'}** (${item.priority || 'medium'}): ${item.description || ''}`)
    : ['- No recommendations generated'];

  const citationLines = citations.length
    ? citations.map(item => `- ${item}`)
    : ['- No evidence citations'];

  const annotationRows = (payload.annotations || []).length
    ? payload.annotations.map(item => `- [${item.createdAt || 'n/a'}] (${item.decision || 'note'}) ${item.target || 'general'} :: ${item.comment || ''}`)
    : ['- No team annotations'];

  const tags = payload.experiment?.tags?.length ? payload.experiment.tags.join(', ') : 'none';
  const note = payload.experiment?.note || 'No analyst notes recorded.';

  return [
    '# Sprint Intelligence Export',
    '',
    '## Reproducibility Metadata',
    ...Object.entries(payload.metadata || {}).map(([key, value]) => `- ${key}: ${value == null ? '' : value}`),
    '',
    '## Sprint KPI Snapshot',
    '| Metric | Value |',
    '| --- | --- |',
    ...metricsRows.map(([label, value]) => `| ${label} | ${value} |`),
    '',
    '## Risks',
    ...riskLines,
    '',
    '## Recommendations',
    ...recLines,
    '',
    '## Evidence Citations',
    ...citationLines,
    '',
    '## Experiment Tags & Notes',
    `- tags: ${tags}`,
    `- note: ${note}`,
    '',
    '## Team Annotations',
    ...annotationRows,
    '',
  ].join('\n');
}
