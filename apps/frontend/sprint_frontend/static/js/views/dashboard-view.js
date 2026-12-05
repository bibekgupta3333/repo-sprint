/* Dashboard tab and the explainability drawer. */

/** Renders the Dashboard tab and its charts; owns metric-drilldown search/sort. */
class DashboardView extends AppComponent {
  renderDashboard() {
    const r = this.state.lastResult;

    if (!r) {
      document.getElementById('dashboard-content').innerHTML = `
      ${buildOrganizationRetrieveCard(this.state, this.app.orgs.getFilteredOrgRuns())}
      ${buildSavedViewsPanel(this.state)}
      ${buildMultiOrgComparisonBoard(this.state)}
      ${buildTimelinePlaybackPanel(this.state, this.app.timeline.getTimelineCurrentRunMeta())}
      ${buildPredictiveAlertsPanel(this.state)}
      <div class="card" style="text-align:center;padding:2.2rem">
        <div style="font-size:2rem;margin-bottom:.5rem">🚀</div>
        <div style="font-size:1rem;font-weight:600;margin-bottom:.25rem">No Active Inference Loaded</div>
        <div style="font-size:.82rem;color:var(--text-sec);margin-bottom:1rem">Run or retrieve a sprint inference to populate the executive dashboard cards.</div>
        ${buildShortcutActionsHtml()}
        <div class="btn-row" style="justify-content:center;margin-top:.6rem">
          <button class="btn btn-ghost" onclick="copyDashboardDeepLink()">Copy Shared Link</button>
        </div>
      </div>
    `;
      this.applyDashboardMotionChoreography();
      this.app.deepLink.syncDeepLinkState();
      this.app.keyboard.refreshFocusableCards();
      return;
    }

    const a = r.sprint_analysis || {};
    const risks = r.identified_risks || [];
    const recs = r.recommendations || [];
    const rm = r.run_metrics || {};

    Object.values(this.state.dashboardCharts).forEach(c => c.destroy && c.destroy());
    this.state.dashboardCharts = {};

    document.getElementById('dashboard-content').innerHTML = `
    ${buildOrganizationRetrieveCard(this.state, this.app.orgs.getFilteredOrgRuns())}
    ${buildSavedViewsPanel(this.state)}
    ${buildMultiOrgComparisonBoard(this.state)}
    ${buildTimelinePlaybackPanel(this.state, this.app.timeline.getTimelineCurrentRunMeta())}
    ${buildPredictiveAlertsPanel(this.state)}
    <div class="grid-auto" style="margin-bottom:1.1rem">
      <div class="stat-card ${colorClass(a.health_score ?? 0)}"><div class="stat-label">Health Score</div><div class="stat-value">${(a.health_score ?? 0).toFixed(1)}</div><div class="stat-sub">${statusLabel(a.health_status)}</div></div>
      <div class="stat-card ${colorClass(a.completion_probability ?? 0)}"><div class="stat-label">Completion</div><div class="stat-value">${(a.completion_probability ?? 0).toFixed(0)}%</div><div class="stat-sub">Prediction</div></div>
      <div class="stat-card cyan"><div class="stat-label">Risks</div><div class="stat-value">${risks.length}</div><div class="stat-sub">Identified</div></div>
      <div class="stat-card violet"><div class="stat-label">Actions</div><div class="stat-value">${recs.length}</div><div class="stat-sub">Recommended</div></div>
      <div class="stat-card green"><div class="stat-label">Latency</div><div class="stat-value">${(rm.latency_seconds ?? 0).toFixed(1)}s</div><div class="stat-sub">Pipeline</div></div>
    </div>
    <div class="grid-2" style="margin-bottom:1rem">
      <div class="card">
        <div class="card-title"><span class="icon">📊</span> Sprint Health Radar</div>
        <div class="chart-container" style="height:250px"><canvas id="dashboard-chart-radar"></canvas></div>
      </div>
      <div class="card">
        <div class="card-title"><span class="icon">⚠️</span> Risk Distribution</div>
        <div class="chart-container" style="height:250px"><canvas id="dashboard-chart-risks"></canvas></div>
      </div>
    </div>
    <div class="card accent-risk">
      <div class="card-title"><span class="icon">💡</span> Top Recommendations</div>
      <div class="item-list">
        ${recs.slice(0, 3).map(rec => {
            const p = rec.priority || 'medium';
            return `<div class="item-card"><div class="item-header"><span class="item-title">${rec.title || 'Recommendation'}</span><span class="badge badge-${p}">${p}</span></div><div class="item-desc">${rec.description || ''}</div></div>`;
          }).join('') || '<div class="item-card"><div class="item-desc">No recommendations yet.</div></div>'}
      </div>
    </div>
    <div class="grid-2" style="margin-top:1rem">
      ${buildExportCenterPanel(this.app.exporter.buildReproducibilityMetadata(), this.app.deepLink.buildShareableDashboardUrl())}
      ${buildExperimentNotesPanel(this.app.experiment.getExperimentRecordForCurrentRun())}
    </div>
    ${buildEvidenceQualityScorecard(this.computeEvidenceScorecard())}
    ${buildMetricDrilldownPanel(this.app.timeline.buildMetricDrilldownRows(r), this.state.drilldown)}
    ${buildTeamAnnotationLayer(this.app.experiment.getTeamAnnotationsForCurrentRun(), risks, recs)}
  `;

    // Render dashboard charts
    setTimeout(() => {
      if (!chartsAvailable()) return;
      const radarCtx = document.getElementById('dashboard-chart-radar');
      if (radarCtx) {
        DashboardView.releaseCanvas(radarCtx, this.state.dashboardCharts.radar);
        this.state.dashboardCharts.radar = new Chart(radarCtx, {
          type: 'radar',
          data: {
            labels: ['Health', 'Delivery', 'Momentum', 'Quality', 'Collaboration', 'Completion'],
            datasets: [{
              data: [a.health_score ?? 0, a.delivery_score ?? 0, a.momentum_score ?? 0, a.quality_score ?? 0, a.collaboration_score ?? 0, a.completion_probability ?? 0],
              borderColor: '#818cf8', backgroundColor: '#818cf820', borderWidth: 2,
              pointBackgroundColor: '#818cf8', pointBorderColor: '#fff', pointBorderWidth: 1, pointRadius: 4,
            }],
          },
          options: {
            responsive: true, maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: { r: { beginAtZero: true, max: 100, ticks: { color: '#64748b', backdropColor: 'transparent' }, grid: { color: '#1a254040' }, angleLines: { color: '#1a254040' }, pointLabels: { color: '#94a3b8', font: { size: 11, weight: '600' } } } },
          },
        });
      }
      const dCtx = document.getElementById('dashboard-chart-risks');
      if (dCtx) {
        const high = risks.filter(item => (item.severity ?? 0) >= 0.7).length;
        const med = risks.filter(item => (item.severity ?? 0) >= 0.4 && (item.severity ?? 0) < 0.7).length;
        const low = risks.filter(item => (item.severity ?? 0) < 0.4).length;
        DashboardView.releaseCanvas(dCtx, this.state.dashboardCharts.risks);
        this.state.dashboardCharts.risks = new Chart(dCtx, {
          type: 'doughnut',
          data: {
            labels: ['High', 'Medium', 'Low'],
            datasets: [{ data: [high, med, low], backgroundColor: ['#fb718560', '#fbbf2460', '#34d39960'], borderColor: ['#fb7185', '#fbbf24', '#34d399'], borderWidth: 2 }],
          },
          options: {
            responsive: true, maintainAspectRatio: false, cutout: '65%',
            plugins: { legend: { position: 'bottom', labels: { color: '#94a3b8', font: { size: 11 }, padding: 16 } } },
          },
        });
      }
    }, 50);

    this.applyDashboardMotionChoreography();
    this.app.deepLink.syncDeepLinkState();
    this.app.keyboard.refreshFocusableCards();
  }

  /**
   * Destroy any chart bound to ``canvas`` (and the previously tracked chart) so a new
   * Chart can be created. Back-to-back renders schedule several deferred chart builds,
   * which otherwise hit Chart.js "Canvas is already in use".
   */
  static releaseCanvas(canvas, previousChart) {
    if (previousChart && previousChart.destroy) previousChart.destroy();
    const existing = typeof Chart.getChart === 'function' ? Chart.getChart(canvas) : null;
    if (existing) existing.destroy();
  }

  applyDashboardMotionChoreography() {
    const revealNodes = document.querySelectorAll('#dashboard-content .card, #dashboard-content .stat-card');
    revealNodes.forEach((node, index) => {
      node.classList.remove('reveal-stage');
      node.style.setProperty('--reveal-delay', `${Math.min(index * 32, 420)}ms`);
      requestAnimationFrame(() => {
        node.classList.add('reveal-stage');
      });
    });
  }

  /** Compute the evidence scorecard and remember it on the state (as before). */
  computeEvidenceScorecard() {
    const scorecard = this.app.timeline.computeEvidenceScorecard();
    this.state.evidenceScorecard = scorecard;
    return scorecard;
  }

  setDrilldownSearch(value) {
    this.state.drilldown.query = String(value || '');
    this.renderDashboard();
  }

  setDrilldownSort(key) {
    const currentKey = this.state.drilldown.sortKey;
    const currentDir = this.state.drilldown.sortDir;
    if (currentKey === key) {
      this.state.drilldown.sortDir = currentDir === 'asc' ? 'desc' : 'asc';
    } else {
      this.state.drilldown.sortKey = key;
      this.state.drilldown.sortDir = key === 'metric' || key === 'category' ? 'asc' : 'desc';
    }
    this.renderDashboard();
  }
}

/** Side drawer explaining score changes and alert evidence. */
class ExplainabilityDrawer extends AppComponent {
  showAlertEvidence(alertId) {
    this.openExplainabilityDrawer('alert', alertId);
  }

  closeExplainabilityDrawer() {
    const drawer = document.getElementById('explain-drawer');
    const backdrop = document.getElementById('explain-backdrop');
    if (drawer) {
      drawer.classList.remove('open');
      drawer.setAttribute('aria-hidden', 'true');
    }
    if (backdrop) {
      backdrop.classList.remove('open');
    }
  }

  async openExplainabilityDrawer(mode = 'timeline', payload = '') {
    const drawer = document.getElementById('explain-drawer');
    const backdrop = document.getElementById('explain-backdrop');
    const titleEl = document.getElementById('explain-drawer-title');
    const contentEl = document.getElementById('explain-drawer-content');
    if (!drawer || !backdrop || !titleEl || !contentEl) return;

    try {
      await this.app.timeline.hydrateTimelineDetailsForCurrent();
    } catch (err) {
      console.warn('Could not load explainability context', err);
    }

    const currentMeta = this.app.timeline.getTimelineCurrentRunMeta();
    const previousMeta = this.app.timeline.getTimelinePreviousRunMeta();
    const currentResult = this.app.timeline.getTimelineCachedResult(currentMeta) || this.state.lastResult;
    const previousResult = this.app.timeline.getTimelineCachedResult(previousMeta);

    let title = 'Explainability';
    let body = '<div>No explainability data available.</div>';

    if (mode === 'alert') {
      const alert = this.state.alerts.find(item => item.id === payload);
      title = alert ? `Evidence: ${alert.title}` : 'Alert Evidence';
      const citations = Array.from(new Set([
        ...(currentResult?.evidence_citations || []),
        ...(currentResult?.rag_context?.evidence_citations || []),
      ].filter(Boolean)));

      body = `
      <div><strong>${escapeHtml(alert?.title || 'Alert')}</strong></div>
      <div style="margin-top:.25rem">${escapeHtml(alert?.description || 'No alert details found.')}</div>
      <div style="margin-top:.4rem;color:var(--text-muted)">${escapeHtml(alert?.evidenceHint || '')}</div>
      <div style="margin-top:.75rem"><strong>Source Links / Citations</strong></div>
      <div class="citation-list">
        ${citations.length ? citations.map(item => {
            const text = escapeHtml(item);
            if (/^https?:\/\//i.test(item)) {
              return `<div class="citation-item"><a href="${text}" target="_blank" rel="noopener noreferrer">${text}</a></div>`;
            }
            return `<div class="citation-item">${text}</div>`;
          }).join('') : '<div class="citation-item">No citation links found for this alert.</div>'}
      </div>
    `;
    } else {
      title = 'Why Score Changed';

      if (!currentResult || !previousResult) {
        body = '<div>At least two timeline runs are required for ranked factor explainability.</div>';
      } else {
        const currentAnalysis = currentResult.sprint_analysis || {};
        const prevAnalysis = previousResult.sprint_analysis || {};

        const metrics = [
          { key: 'delivery_score', label: 'Delivery', invert: false },
          { key: 'momentum_score', label: 'Momentum', invert: false },
          { key: 'quality_score', label: 'Quality', invert: false },
          { key: 'collaboration_score', label: 'Collaboration', invert: false },
          { key: 'completion_probability', label: 'Completion Probability', invert: false },
          { key: 'dependency_risk_score', label: 'Dependency Risk', invert: true },
        ];

        const ranked = metrics.map(metric => {
          const curr = asNumber(currentAnalysis[metric.key], NaN);
          const prev = asNumber(prevAnalysis[metric.key], NaN);
          if (!Number.isFinite(curr) || !Number.isFinite(prev)) return null;
          const rawDelta = curr - prev;
          const impactDelta = metric.invert ? -rawDelta : rawDelta;
          return {
            ...metric,
            rawDelta,
            impactDelta,
            magnitude: Math.abs(rawDelta),
          };
        }).filter(Boolean)
          .sort((a, b) => b.magnitude - a.magnitude);

        const citations = Array.from(new Set([
          ...(currentResult.evidence_citations || []),
          ...(currentResult.rag_context?.evidence_citations || []),
        ].filter(Boolean)));

        body = `
        <div>
          Comparing ${escapeHtml(previousMeta?.run_id || 'previous run')} → ${escapeHtml(currentMeta?.run_id || 'current run')}
        </div>
        <div class="factor-list">
          ${ranked.length ? ranked.map(item => {
              const direction = item.impactDelta >= 0 ? '↑' : '↓';
              const deltaText = `${direction} ${Math.abs(item.rawDelta).toFixed(1)}`;
              const width = Math.max(6, Math.min(100, item.magnitude));
              return `<div class="factor-item">
              <div class="factor-head"><span>${escapeHtml(item.label)}</span><span>${deltaText}</span></div>
              <div class="factor-bar"><span style="width:${width}%"></span></div>
            </div>`;
            }).join('') : '<div class="factor-item">No comparable metrics found across the selected runs.</div>'}
        </div>
        <div><strong>Source Links / Citations</strong></div>
        <div class="citation-list">
          ${citations.length ? citations.map(item => {
              const text = escapeHtml(item);
              if (/^https?:\/\//i.test(item)) {
                return `<div class="citation-item"><a href="${text}" target="_blank" rel="noopener noreferrer">${text}</a></div>`;
              }
              return `<div class="citation-item">${text}</div>`;
            }).join('') : '<div class="citation-item">No citation links found for these runs.</div>'}
        </div>
      `;
      }
    }

    titleEl.textContent = title;
    contentEl.innerHTML = body;

    drawer.classList.add('open');
    drawer.setAttribute('aria-hidden', 'false');
    backdrop.classList.add('open');
  }
}
