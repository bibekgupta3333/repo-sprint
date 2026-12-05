/* Pure HTML builders for the dashboard panels. Each takes the data it renders. */

function buildOrganizationRetrieveCard(state, filteredRuns) {
  const organizations = state.organizationIndex || [];
  const selectedOrg = state.selectedOrganization;
  const selectedMeta = organizations.find(item => item.organization === selectedOrg) || null;

  const options = organizations.length
    ? organizations.map(item => {
      const isSelected = item.organization === selectedOrg ? 'selected' : '';
      return `<option value="${escapeHtml(item.organization)}" ${isSelected}>${escapeHtml(item.organization)} (${item.run_count || 0})</option>`;
    }).join('')
    : '<option value="">No organizations with recorded inference</option>';

  const latestStamp = selectedMeta?.latest_timestamp
    ? `${formatRelativeTime(selectedMeta.latest_timestamp)} (${new Date(selectedMeta.latest_timestamp).toLocaleString()})`
    : 'No runs recorded yet';

  const runItems = filteredRuns.length
    ? filteredRuns.map(run => {
      const summary = run.summary || {};
      const health = typeof summary.health_score === 'number' ? summary.health_score.toFixed(1) : 'n/a';
      const completion = typeof summary.completion_probability === 'number' ? `${summary.completion_probability.toFixed(0)}%` : 'n/a';
      const isActive = state.selectedRunId && state.selectedRunId === run.run_id ? 'active' : '';
      const encodedRunId = encodeURIComponent(run.run_id || '');
      return `<div class="org-run-item ${isActive}">
        <div class="org-run-meta">
          <div class="org-run-main">Run ${escapeHtml(run.run_id || 'unknown')}</div>
          <div class="org-run-sub">${escapeHtml(formatRelativeTime(run.created_at))} · ${escapeHtml(run.source || 'analyze')} · ${escapeHtml(run.eval_mode || 'resilient')}</div>
          <div class="org-run-kpis">
            <span class="org-pill">Health ${health}</span>
            <span class="org-pill">Completion ${completion}</span>
            <span class="org-pill">Risks ${summary.risk_count ?? 0}</span>
          </div>
        </div>
        <div class="org-run-actions">
          <button class="btn btn-ghost btn-sm" onclick="retrieveOrganizationResult(decodeURIComponent('${encodedRunId}'))">Load Run</button>
        </div>
      </div>`;
    }).join('')
    : '<div class="org-empty">Select an organization and retrieve recorded inference runs.</div>';

  return `
    <div class="card org-retrieve-card" style="margin-bottom:1.25rem">
      <div class="card-title"><span class="icon">🧭</span> Retrieve Recorded Inference By Organization</div>
      <div class="org-retrieve-grid">
        <div class="form-group" style="margin:0">
          <label for="org-select">Organization</label>
          <select id="org-select" onchange="onOrganizationChange(this.value)">
            ${options}
          </select>
        </div>
        <div class="btn-row">
          <button class="btn btn-secondary" onclick="refreshOrganizationIndex().then(() => renderDashboard())">↻ Refresh</button>
          <button class="btn btn-primary" onclick="retrieveOrganizationResult()" ${organizations.length ? '' : 'disabled'}>Retrieve Latest</button>
        </div>
      </div>
      <div class="org-meta-row">
        <span class="org-pill">${selectedMeta ? `${selectedMeta.run_count || 0} runs` : '0 runs'}</span>
        <span class="org-pill">${filteredRuns.length} filtered</span>
        <span class="org-meta-text">${escapeHtml(latestStamp)}</span>
      </div>
      <div class="org-run-list">
        ${runItems}
      </div>
    </div>
  `;
}

function buildSavedViewsPanel(state) {
  const organizations = state.organizationIndex || [];
  const orgOptions = organizations.length
    ? organizations.map(item => {
      const selected = (state.filters.organization || '') === item.organization ? 'selected' : '';
      return `<option value="${escapeHtml(item.organization)}" ${selected}>${escapeHtml(item.organization)}</option>`;
    }).join('')
    : '<option value="">No organizations</option>';

  const sourceOptions = [
    { value: 'all', label: 'Any Source' },
    { value: 'analyze', label: 'Analyze' },
    { value: 'analyze_sprint', label: 'Analyze Sprint JSON' },
    { value: 'analyze_query', label: 'Analyze Query' },
    { value: 'analyze_mock', label: 'Analyze Mock' },
  ];

  const presets = Object.entries(state.filterPresets || {})
    .sort(([, a], [, b]) => String(b?.updatedAt || '').localeCompare(String(a?.updatedAt || '')));

  return `
    <div class="card" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">🗂️</span> Saved Views & Filters</div>
      <div class="saved-views-row">
        <div class="form-group" style="margin:0">
          <label for="view-filter-org">Organization</label>
          <select id="view-filter-org">${orgOptions}</select>
        </div>
        <div class="form-group" style="margin:0">
          <label for="view-filter-date">Date Range</label>
          <select id="view-filter-date">
            <option value="all" ${state.filters.dateRange === 'all' ? 'selected' : ''}>All Time</option>
            <option value="7" ${state.filters.dateRange === '7' ? 'selected' : ''}>Last 7 days</option>
            <option value="14" ${state.filters.dateRange === '14' ? 'selected' : ''}>Last 14 days</option>
            <option value="30" ${state.filters.dateRange === '30' ? 'selected' : ''}>Last 30 days</option>
            <option value="90" ${state.filters.dateRange === '90' ? 'selected' : ''}>Last 90 days</option>
          </select>
        </div>
        <div class="form-group" style="margin:0">
          <label for="view-filter-risk">Risk Threshold</label>
          <select id="view-filter-risk">
            <option value="all" ${state.filters.riskThreshold === 'all' ? 'selected' : ''}>Any</option>
            <option value="1" ${state.filters.riskThreshold === '1' ? 'selected' : ''}>1+</option>
            <option value="2" ${state.filters.riskThreshold === '2' ? 'selected' : ''}>2+</option>
            <option value="3" ${state.filters.riskThreshold === '3' ? 'selected' : ''}>3+</option>
            <option value="5" ${state.filters.riskThreshold === '5' ? 'selected' : ''}>5+</option>
          </select>
        </div>
        <div class="form-group" style="margin:0">
          <label for="view-filter-source">Source Mode</label>
          <select id="view-filter-source">
            ${sourceOptions.map(source => `<option value="${source.value}" ${state.filters.sourceMode === source.value ? 'selected' : ''}>${source.label}</option>`).join('')}
          </select>
        </div>
      </div>

      <div class="btn-row" style="margin-bottom:.4rem">
        <button class="btn btn-secondary" onclick="applyViewFiltersFromControls()">Apply Filters</button>
        <button class="btn btn-ghost" onclick="resetViewFilters()">Reset</button>
      </div>

      <div class="saved-views-preset-row">
        <input id="preset-name-input" type="text" placeholder="Preset name (e.g. weekly-risk-watch)" />
        <button class="btn btn-primary" onclick="saveCurrentFilterPreset()">Save Preset</button>
      </div>

      <div class="saved-views-list">
        ${presets.length ? presets.map(([name]) => {
          const encodedName = encodeURIComponent(name);
          return `<div class="preset-chip">
            <span>${escapeHtml(name)}</span>
            <button title="Apply preset" onclick="applyFilterPreset(decodeURIComponent('${encodedName}'))">↺</button>
            <button title="Delete preset" onclick="deleteFilterPreset(decodeURIComponent('${encodedName}'))">✕</button>
          </div>`;
        }).join('') : '<span class="org-meta-text">No presets saved yet.</span>'}
      </div>
    </div>
  `;
}

function buildMultiOrgComparisonBoard(state) {
  const organizations = state.organizationIndex || [];

  const selector = organizations.length
    ? organizations.map(item => {
      const encodedOrg = encodeURIComponent(item.organization);
      const checked = state.comparisonSelection.includes(item.organization) ? 'checked' : '';
      return `<label class="compare-check">
        <input type="checkbox" ${checked} onchange="toggleOrgForComparison(decodeURIComponent('${encodedOrg}'), this.checked)">
        <span>${escapeHtml(item.organization)}</span>
      </label>`;
    }).join('')
    : '<div class="org-empty">No organizations available for comparison.</div>';

  const healthValues = state.comparisonResults.map(item => item.health).filter(v => Number.isFinite(v));
  const completionValues = state.comparisonResults.map(item => item.completion).filter(v => Number.isFinite(v));
  const avgHealth = healthValues.length ? healthValues.reduce((a, b) => a + b, 0) / healthValues.length : NaN;
  const avgCompletion = completionValues.length ? completionValues.reduce((a, b) => a + b, 0) / completionValues.length : NaN;

  const cards = state.comparisonResults.length
    ? state.comparisonResults.map(item => {
      const healthDiff = Number.isFinite(avgHealth) && Number.isFinite(item.health) ? item.health - avgHealth : 0;
      const completionDiff = Number.isFinite(avgCompletion) && Number.isFinite(item.completion)
        ? item.completion - avgCompletion
        : 0;
      const varianceClass = healthDiff > 1 ? 'positive' : healthDiff < -1 ? 'negative' : 'neutral';
      const varianceSign = healthDiff > 0 ? '↑' : healthDiff < 0 ? '↓' : '→';
      const confidence = Math.max(0, Math.min(100, asNumber(item.confidence, 0)));
      const completionText = Number.isFinite(item.completion) ? `${item.completion.toFixed(0)}%` : 'n/a';
      const healthText = Number.isFinite(item.health) ? item.health.toFixed(1) : 'n/a';

      return `<div class="compare-card">
        <div class="org-name">${escapeHtml(item.organization)}</div>
        <div class="org-meta">${escapeHtml(formatRelativeTime(item.createdAt))}</div>
        <div class="compare-kpis">
          <div class="compare-kpi"><div class="k">Health</div><div class="v">${healthText}</div></div>
          <div class="compare-kpi"><div class="k">Completion</div><div class="v">${completionText}</div></div>
          <div class="compare-kpi"><div class="k">Risks</div><div class="v">${item.riskCount}</div></div>
          <div class="compare-kpi"><div class="k">Comp Δ</div><div class="v">${completionDiff >= 0 ? '+' : ''}${completionDiff.toFixed(1)}</div></div>
        </div>
        <div class="variance-chip ${varianceClass}">${varianceSign} ${Math.abs(healthDiff).toFixed(1)} vs cohort mean</div>
        <div class="confidence-wrap">
          <div class="confidence-label"><span>Confidence Ribbon</span><span>${confidence.toFixed(0)}%</span></div>
          <div class="confidence-ribbon"><span style="width:${confidence}%"></span></div>
        </div>
      </div>`;
    }).join('')
    : '<div class="org-empty">Select 2-6 organizations and click Compare Selected.</div>';

  return `
    <div class="card" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">📚</span> Multi-Org Comparison Board</div>
      <div class="comparison-toolbar">
        <div class="compare-select-grid">${selector}</div>
        <div class="btn-row" style="align-items:center">
          <button class="btn btn-primary" onclick="loadMultiOrgComparison()">Compare Selected</button>
          <span style="font-size:.64rem;color:var(--text-muted)">Pick 2 to 6 organizations</span>
        </div>
      </div>
      <div class="compare-grid">${cards}</div>
    </div>
  `;
}

function buildTimelinePlaybackPanel(state, currentMeta) {
  const organizations = state.organizationIndex || [];
  const selectedOrg = state.timeline.org || state.selectedOrganization || '';
  const options = organizations.length
    ? organizations.map(item => {
      const selected = item.organization === selectedOrg ? 'selected' : '';
      return `<option value="${escapeHtml(item.organization)}" ${selected}>${escapeHtml(item.organization)}</option>`;
    }).join('')
    : '<option value="">No organization</option>';

  if (!selectedOrg || !state.timeline.runs.length) {
    return `
      <div class="card" style="margin-bottom:1rem">
        <div class="card-title"><span class="icon">⏱️</span> Timeline Playback</div>
        <div class="form-row" style="margin-bottom:.55rem">
          <div class="form-group" style="margin:0">
            <label>Timeline Organization</label>
            <select onchange="onOrganizationChange(this.value)">${options}</select>
          </div>
          <div class="btn-row" style="align-items:end">
            <button class="btn btn-secondary" onclick="loadOrganizationHistory(AppState.selectedOrganization, { rerender: true })">Load Timeline</button>
          </div>
        </div>
        <div class="org-empty">No timeline runs loaded for this organization yet.</div>
      </div>
    `;
  }

  const currentSummary = currentMeta?.summary || {};
  const events = computeTimelineEvents(state.timeline.runs);
  const currentEvents = events.filter(item => item.index === state.timeline.currentIndex);
  const completionText = typeof currentSummary.completion_probability === 'number'
    ? `${currentSummary.completion_probability.toFixed(0)}%`
    : 'n/a';

  return `
    <div class="card" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">⏱️</span> Timeline Playback for Sprint Runs</div>
      <div class="timeline-controls">
        <div>
          <div class="form-group" style="margin:0 0 .4rem 0">
            <label>Timeline Organization</label>
            <select onchange="onOrganizationChange(this.value)">${options}</select>
          </div>
          <input
            class="timeline-range"
            type="range"
            min="0"
            max="${state.timeline.runs.length - 1}"
            value="${state.timeline.currentIndex}"
            oninput="setTimelineRunIndex(Number(this.value))"
          >
        </div>
        <div class="btn-row">
          <button class="btn btn-secondary" onclick="toggleTimelinePlayback()">${state.timeline.playing ? 'Pause' : 'Play'} Timeline</button>
          <button class="btn btn-ghost" onclick="openExplainabilityDrawer('timeline')">Why Score Changed</button>
        </div>
      </div>

      <div class="timeline-board">
        <div class="timeline-stage">
          <div class="run-title">Run ${escapeHtml(currentMeta?.run_id || 'unknown')}</div>
          <div class="run-sub">${escapeHtml(formatRelativeTime(currentMeta?.created_at))} · Source: ${escapeHtml(currentMeta?.source || 'analyze')}</div>
          <div class="org-run-kpis" style="margin-top:.32rem">
            <span class="org-pill">Health ${typeof currentSummary.health_score === 'number' ? currentSummary.health_score.toFixed(1) : 'n/a'}</span>
            <span class="org-pill">Completion ${completionText}</span>
            <span class="org-pill">Risks ${currentSummary.risk_count ?? 0}</span>
          </div>
        </div>
        <div class="timeline-events">
          ${currentEvents.length ? currentEvents.map(eventItem => `<div class="timeline-event-item ${eventItem.severity}"><span>${escapeHtml(eventItem.title)}</span><span>${escapeHtml(eventItem.message)}</span></div>`).join('') : '<div class="org-empty" style="margin-top:.4rem">No event markers on this run.</div>'}
        </div>
      </div>
    </div>
  `;
}

function buildPredictiveAlertsPanel(state) {
  const alertRows = state.alerts.length
    ? state.alerts.map(item => {
      const encoded = encodeURIComponent(item.id);
      return `<div class="alert-item ${item.severity}">
        <div class="alert-head">
          <div class="alert-title">${escapeHtml(item.title)}</div>
          <span class="badge badge-${item.severity === 'high' ? 'high' : item.severity === 'medium' ? 'medium' : 'info'}">${escapeHtml(item.severity)}</span>
        </div>
        <div class="alert-desc">${escapeHtml(item.description)}</div>
        <div class="alert-meta">${escapeHtml(item.evidenceHint || '')}</div>
        <div class="btn-row" style="margin-top:.35rem">
          <button class="btn btn-ghost btn-sm" onclick="showAlertEvidence(decodeURIComponent('${encoded}'))">Show Evidence</button>
        </div>
      </div>`;
    }).join('')
    : '<div class="org-empty">No predictive alerts detected yet. Load timeline or comparison data to evaluate alert rules.</div>';

  return `
    <div class="card" style="margin-bottom:1.1rem">
      <div class="card-title"><span class="icon">🚨</span> Predictive Alerts Panel</div>
      <div class="alerts-list">${alertRows}</div>
    </div>
  `;
}

function buildExportCenterPanel(metadata, shareUrl) {

  return `
    <div class="card accent-inference" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">📤</span> Export Center</div>
      <div class="export-meta-grid">
        <span class="org-pill">Run ${escapeHtml(metadata.run_id || 'latest')}</span>
        <span class="org-pill">Eval ${escapeHtml(metadata.eval_mode || 'resilient')}</span>
        <span class="org-pill">Input ${escapeHtml(metadata.input_mode || 'json')}</span>
        <span class="org-pill">Fingerprint ${escapeHtml(metadata.reproducibility_fingerprint || '')}</span>
      </div>
      <div class="btn-row" style="margin:.7rem 0 .55rem">
        <button class="btn btn-secondary" onclick="exportCurrentRun('json')">Export JSON</button>
        <button class="btn btn-secondary" onclick="exportCurrentRun('md')">Export Markdown</button>
        <button class="btn btn-primary" onclick="exportCurrentRun('pdf')">Export PDF</button>
        <button class="btn btn-ghost" onclick="copyDashboardDeepLink()">Copy Shared Link</button>
      </div>
      <div class="share-link-preview" title="${escapeHtml(shareUrl)}">${escapeHtml(shareUrl)}</div>
    </div>
  `;
}

function buildExperimentNotesPanel(record) {
  const tags = Array.isArray(record.tags) ? record.tags.join(', ') : '';
  const lastUpdated = record.updatedAt ? `Last updated ${formatRelativeTime(record.updatedAt)}` : 'No experiment notes saved yet';

  return `
    <div class="card accent-inference" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">🧪</span> Experiment Tags & Notes</div>
      <div class="form-group" style="margin-bottom:.55rem">
        <label for="experiment-tags-input">Tags</label>
        <input id="experiment-tags-input" type="text" placeholder="baseline, strict-mode, lora-v2" value="${escapeHtml(tags)}" />
      </div>
      <div class="form-group" style="margin-bottom:.55rem">
        <label for="experiment-note-input">Analyst Notes</label>
        <textarea id="experiment-note-input" rows="4" placeholder="Record hypothesis, anomalies, or reproducibility notes...">${escapeHtml(record.note || '')}</textarea>
      </div>
      <div class="btn-row">
        <button class="btn btn-primary" onclick="saveExperimentNotes()">Save Notes</button>
      </div>
      <div class="org-meta-text" style="margin-top:.45rem">${escapeHtml(lastUpdated)}</div>
    </div>
  `;
}

function buildEvidenceQualityScorecard(scorecard) {
  const current = scorecard.current;
  if (!current) {
    return `
      <div class="card accent-evidence" style="margin-bottom:1rem">
        <div class="card-title"><span class="icon">🧲</span> Evidence Quality Scorecard</div>
        <div class="org-empty">No evidence trend data available. Load timeline runs to compute citation and reliability trends.</div>
      </div>
    `;
  }

  const citation = Number.isFinite(current.citationScore) ? current.citationScore.toFixed(2) : 'n/a';
  const reliability = Number.isFinite(current.reliability) ? `${current.reliability.toFixed(1)}%` : 'n/a';
  const coverage = Number.isFinite(current.coverage) ? `${current.coverage.toFixed(1)}%` : 'n/a';

  return `
    <div class="card accent-evidence" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">🧲</span> Evidence Quality Scorecard</div>
      <div class="scorecard-grid">
        <div class="score-pill">
          <div class="k">Citation Quality</div>
          <div class="v">${citation}</div>
          <div class="delta ${scorecard.citationDelta >= 0 ? 'pos' : 'neg'}">${formatSignedNumber(scorecard.citationDelta, 2)} vs previous</div>
        </div>
        <div class="score-pill">
          <div class="k">Source Reliability</div>
          <div class="v">${reliability}</div>
          <div class="delta ${scorecard.reliabilityDelta >= 0 ? 'pos' : 'neg'}">${formatSignedNumber(scorecard.reliabilityDelta, 1)} vs previous</div>
        </div>
        <div class="score-pill">
          <div class="k">Citation Coverage</div>
          <div class="v">${coverage}</div>
          <div class="delta ${scorecard.coverageDelta >= 0 ? 'pos' : 'neg'}">${formatSignedNumber(scorecard.coverageDelta, 1)} vs previous</div>
        </div>
      </div>
      <div class="evidence-trends">
        <div class="trend-block">
          <div class="trend-head">Citation Trend</div>
          ${buildSparkBars(scorecard.points, 'citationScore', 1)}
        </div>
        <div class="trend-block">
          <div class="trend-head">Reliability Trend</div>
          ${buildSparkBars(scorecard.points, 'reliability', 100)}
        </div>
      </div>
    </div>
  `;
}

function buildMetricDrilldownPanel(allRows, drilldown) {
  const query = (drilldown.query || '').trim().toLowerCase();
  const searchedRows = query
    ? allRows.filter(row => `${row.category} ${row.metricLabel}`.toLowerCase().includes(query))
    : allRows;
  const rows = sortDrilldownRows(searchedRows, drilldown);

  const body = rows.length
    ? rows.slice(0, 160).map(row => {
      const deltaClass = Number.isFinite(row.delta)
        ? (row.delta >= 0 ? 'pos' : 'neg')
        : '';
      const zClass = Number.isFinite(row.zDelta)
        ? (row.zDelta >= 0 ? 'pos' : 'neg')
        : '';

      return `<tr>
        <td>${escapeHtml(row.category)}</td>
        <td>${escapeHtml(row.metricLabel)}</td>
        <td>${row.value.toFixed(3)}</td>
        <td>${Number.isFinite(row.previousValue) ? row.previousValue.toFixed(3) : '—'}</td>
        <td class="${deltaClass}">${formatSignedNumber(row.delta, 3)}</td>
        <td class="${zClass}">${formatSignedNumber(row.zDelta, 2)}</td>
      </tr>`;
    }).join('')
    : '<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">No feature metrics match the current filter.</td></tr>';

  return `
    <div class="card accent-inference" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">🧮</span> Metric Drilldown (Feature Delta + Z-Score)</div>
      <div class="drilldown-toolbar">
        <input
          type="text"
          value="${escapeHtml(drilldown.query || '')}"
          placeholder="Search metric or category"
          oninput="setDrilldownSearch(this.value)"
        />
        <span class="org-meta-text">${rows.length} metrics shown</span>
      </div>
      <div class="drilldown-table-wrap">
        <table class="drilldown-table">
          <thead>
            <tr>
              <th><button onclick="setDrilldownSort('category')">Category ${sortIndicator(drilldown, 'category')}</button></th>
              <th><button onclick="setDrilldownSort('metric')">Metric ${sortIndicator(drilldown, 'metric')}</button></th>
              <th><button onclick="setDrilldownSort('value')">Current ${sortIndicator(drilldown, 'value')}</button></th>
              <th>Previous</th>
              <th><button onclick="setDrilldownSort('delta')">Delta ${sortIndicator(drilldown, 'delta')}</button></th>
              <th><button onclick="setDrilldownSort('z_delta')">Z-Delta ${sortIndicator(drilldown, 'z_delta')}</button></th>
            </tr>
          </thead>
          <tbody>${body}</tbody>
        </table>
      </div>
    </div>
  `;
}

function buildTeamAnnotationLayer(records, risks = [], recs = []) {
  const targets = [
    ...risks.slice(0, 8).map((item, index) => ({
      value: `risk:${index + 1}:${item.risk_type || 'risk'}`,
      label: `Risk · ${(item.risk_type || 'risk').replace(/_/g, ' ')}`,
    })),
    ...recs.slice(0, 8).map((item, index) => ({
      value: `rec:${index + 1}:${item.title || 'recommendation'}`,
      label: `Recommendation · ${item.title || 'recommendation'}`,
    })),
  ];

  const options = targets.length
    ? targets.map(target => `<option value="${escapeHtml(target.value)}">${escapeHtml(target.label)}</option>`).join('')
    : '';

  const list = records.length
    ? records.map(item => {
      const encodedId = encodeURIComponent(item.id || '');
      return `<div class="annotation-item">
        <div class="annotation-head">
          <span class="badge badge-${item.decision === 'escalate' ? 'high' : item.decision === 'accept' ? 'low' : 'info'}">${escapeHtml(item.decision || 'note')}</span>
          <span class="annotation-meta">${escapeHtml(item.author || 'analyst')} · ${escapeHtml(formatRelativeTime(item.createdAt))}</span>
        </div>
        <div class="annotation-target">${escapeHtml(item.target || 'general')}</div>
        <div class="annotation-comment">${escapeHtml(item.comment || '')}</div>
        <div class="btn-row" style="margin-top:.4rem">
          <button class="btn btn-ghost btn-sm" onclick="deleteTeamAnnotation(decodeURIComponent('${encodedId}'))">Remove</button>
        </div>
      </div>`;
    }).join('')
    : '<div class="org-empty">No team annotations yet. Add comments and decisions for risks or recommendations.</div>';

  return `
    <div class="card accent-risk" style="margin-bottom:1rem">
      <div class="card-title"><span class="icon">🗳️</span> Team Annotation Layer</div>
      <div class="form-row-3" style="margin-bottom:.5rem">
        <div class="form-group" style="margin:0">
          <label for="annotation-type">Type</label>
          <select id="annotation-type">
            <option value="general">General</option>
            <option value="risk">Risk</option>
            <option value="recommendation">Recommendation</option>
          </select>
        </div>
        <div class="form-group" style="margin:0">
          <label for="annotation-target">Target</label>
          <select id="annotation-target">
            <option value="general">General sprint context</option>
            ${options}
          </select>
        </div>
        <div class="form-group" style="margin:0">
          <label for="annotation-decision">Decision</label>
          <select id="annotation-decision">
            <option value="monitor">Monitor</option>
            <option value="accept">Accept</option>
            <option value="defer">Defer</option>
            <option value="escalate">Escalate</option>
          </select>
        </div>
      </div>
      <div class="form-row" style="margin-bottom:.5rem">
        <div class="form-group" style="margin:0">
          <label for="annotation-author">Author</label>
          <input id="annotation-author" type="text" placeholder="e.g. PM, Eng Lead" />
        </div>
        <div class="form-group" style="margin:0">
          <label for="annotation-comment">Comment</label>
          <input id="annotation-comment" type="text" placeholder="Decision rationale or follow-up action" />
        </div>
      </div>
      <div class="btn-row" style="margin-bottom:.6rem">
        <button class="btn btn-primary" onclick="saveTeamAnnotation()">Add Decision Log Entry</button>
      </div>
      <div class="annotation-list">${list}</div>
    </div>
  `;
}
