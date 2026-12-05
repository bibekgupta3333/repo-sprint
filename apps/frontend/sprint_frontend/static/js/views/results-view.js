/* Results, Dependencies and Interventions tabs. */

/** Renders an analysis result into the Analyze, Results, Dependencies and Interventions tabs. */
class ResultsView extends AppComponent {
  renderResults(r) {
    const resultsArea = document.getElementById('results-area');

    const a = r.sprint_analysis || {};
    const health = a.health_score ?? 0;
    const comp = a.completion_probability ?? 0;
    const deliv = a.delivery_score ?? 0;
    const mom = a.momentum_score ?? 0;
    const qual = a.quality_score ?? 0;
    const collab = a.collaboration_score ?? 0;
    const depRisk = a.dependency_risk_score ?? 0;

    // Score grid
    document.getElementById('score-grid').innerHTML = `
    <div class="stat-card ${colorClass(health)}"><div class="stat-label">Health Score</div><div class="stat-value">${health.toFixed(1)}</div><div class="stat-sub">${statusLabel(a.health_status)}</div></div>
    <div class="stat-card ${colorClass(comp)}"><div class="stat-label">Completion</div><div class="stat-value">${comp.toFixed(0)}%</div><div class="stat-sub">Predicted probability</div></div>
    <div class="stat-card ${colorClass(deliv)}"><div class="stat-label">Delivery</div><div class="stat-value">${deliv.toFixed(1)}</div><div class="stat-sub">Issue + PR rate</div></div>
    <div class="stat-card ${colorClass(mom)}"><div class="stat-label">Momentum</div><div class="stat-value">${mom.toFixed(1)}</div><div class="stat-sub">Commit frequency</div></div>
    <div class="stat-card ${colorClass(qual)}"><div class="stat-label">Quality</div><div class="stat-value">${qual.toFixed(1)}</div><div class="stat-sub">Code concentration</div></div>
    <div class="stat-card ${colorClass(collab)}"><div class="stat-label">Collaboration</div><div class="stat-value">${collab.toFixed(1)}</div><div class="stat-sub">Author participation</div></div>
    <div class="stat-card ${colorClass(100 - depRisk)}"><div class="stat-label">Dep Risk</div><div class="stat-value">${depRisk.toFixed(1)}</div><div class="stat-sub">Cross-repo propagation</div></div>
  `;

    // Research metrics
    const rm = r.run_metrics || {};
    const cq = rm.citation_quality || {};
    const counts = rm.counts || {};
    const f1Warnings = rm.f1_warnings || [];
    const f1Sub = f1Warnings.length ? 'Not computable for this input' : 'Target ≥0.85';
    const f1Val = (rm.f1_score != null) ? rm.f1_score.toFixed(3) : 'N/A';
    const f1Title = f1Warnings.length ? ` title="${f1Warnings.join(' • ').replace(/"/g,'&quot;')}"` : '';
    const warnBanner = f1Warnings.length
      ? `<div class="f1-warning" style="grid-column:1/-1;margin-bottom:.5rem;padding:.6rem .9rem;background:#fff7ed;border:1px solid #fed7aa;border-radius:.5rem;color:#9a3412;font-size:.85rem"><strong>⚠ F1 not available:</strong> ${f1Warnings.join(' ')}</div>`
      : '';
    document.getElementById('run-metrics').innerHTML = `
    ${warnBanner}
    <div class="metric-tile"><div class="m-label">Latency</div><div class="m-val">${(rm.latency_seconds ?? 0).toFixed(2)}s</div><div class="m-sub">End-to-end pipeline</div></div>
    <div class="metric-tile"${f1Title}><div class="m-label">F1 Score</div><div class="m-val">${f1Val}</div><div class="m-sub">${f1Sub}</div></div>
    <div class="metric-tile"><div class="m-label">Parse Success</div><div class="m-val">${rm.parse_success_rate != null ? (rm.parse_success_rate * 100).toFixed(0) + '%' : '—'}</div><div class="m-sub">LLM output quality</div></div>
    <div class="metric-tile"><div class="m-label">Fallback Rate</div><div class="m-val">${rm.fallback_rate != null ? (rm.fallback_rate * 100).toFixed(0) + '%' : '—'}</div><div class="m-sub">Deterministic fallback</div></div>
    <div class="metric-tile"><div class="m-label">Citation Quality</div><div class="m-val">${(cq.score ?? 0).toFixed(2)}</div><div class="m-sub">${cq.non_empty_citations ?? 0}/${cq.total_citations ?? 0} citations</div></div>
    <div class="metric-tile"><div class="m-label">Analysis Source</div><div class="m-val" style="font-size:.85rem">${(rm.source_breakdown || {}).analysis || '—'}</div><div class="m-sub">LLM / fallback / error</div></div>
    <div class="metric-tile"><div class="m-label">Risk Source</div><div class="m-val" style="font-size:.85rem">${(rm.source_breakdown || {}).risk || '—'}</div><div class="m-sub">${counts.risks ?? 0} risks detected</div></div>
    <div class="metric-tile"><div class="m-label">Rec Source</div><div class="m-val" style="font-size:.85rem">${(rm.source_breakdown || {}).recommendation || '—'}</div><div class="m-sub">${counts.recommendations ?? 0} recommendations</div></div>
  `;

    // Features breakdown
    this.renderFeatures(r.features || {});

    // Charts
    this.renderCharts(r);

    // Recommendations on analysis page
    const recs = Array.isArray(r.recommendations) ? r.recommendations : [];
    const analyzeRecSource = document.getElementById('analyze-recs-source');
    const analyzeRecList = document.getElementById('analyze-recs-list');
    if (analyzeRecSource) analyzeRecSource.innerHTML = sourceBadge(r.recommendation_source);
    if (analyzeRecList) {
      analyzeRecList.innerHTML = buildRecommendationsHtml(
        recs,
        'No recommendations generated yet. Run an analysis first.'
      );
    }

    // Risks, evidence, and narrative on analysis page
    const risks = Array.isArray(r.identified_risks) ? r.identified_risks : [];
    const analyzeRiskSource = document.getElementById('analyze-risk-source');
    const analyzeRiskList = document.getElementById('analyze-risks');
    const analyzeDepGraph = document.getElementById('analyze-dep-graph');
    const analyzeRag = document.getElementById('analyze-rag');
    const analyzeNarrative = document.getElementById('analyze-narrative');
    if (analyzeRiskSource) analyzeRiskSource.innerHTML = sourceBadge(r.risk_source);
    if (analyzeRiskList) {
      analyzeRiskList.innerHTML = buildRisksHtml(
        risks,
        'No risks identified in this analysis.'
      );
    }
    if (analyzeDepGraph) analyzeDepGraph.innerHTML = buildDependenciesHtml(r);
    if (analyzeRag) analyzeRag.innerHTML = buildRagHtml(r);
    if (analyzeNarrative) {
      const analyzeNarrativeText = r.narrative_explanation || 'No narrative generated.';
      analyzeNarrative.innerHTML = renderNarrativeMarkdown(analyzeNarrativeText);
    }

    // Show results on analyze page
    resultsArea.classList.add('visible');

    // Also populate results page
    this.renderResultsPage(r);
    this.renderDependenciesPage(r);
    this.renderRecommendationsPage(r);

    const eLogs = r.execution_logs || [];
    const errs = r.errors || [];
    const analyzeExecLogs = document.getElementById('analyze-exec-logs');
    if (analyzeExecLogs) {
      analyzeExecLogs.innerHTML =
        eLogs.map(l => `<div>${l}</div>`).join('') +
        (errs.length ? '<div style="color:var(--rose);margin-top:.3rem">-- Errors --</div>' : '') +
        errs.map(e => `<div style="color:#fda4af">! ${e}</div>`).join('');
    }

    this.app.dashboard.renderDashboard();
    this.app.keyboard.refreshFocusableCards();
  }

  renderFeatures(feats) {
    document.getElementById('features-panel').innerHTML = buildFeaturesHtml(feats);
  }

  renderCharts(r) {
    const a = r.sprint_analysis || {};

    // Destroy existing charts
    Object.values(this.state.charts).forEach(c => c.destroy && c.destroy());
    this.state.charts = {};
    if (!chartsAvailable()) return;

    // Health radar chart
    const radarCtx = document.getElementById('chart-radar');
    if (radarCtx) {
      this.state.charts.radar = new Chart(radarCtx, {
        type: 'radar',
        data: {
          labels: ['Health', 'Delivery', 'Momentum', 'Quality', 'Collaboration', 'Completion'],
          datasets: [{
            label: 'Sprint Scores',
            data: [
              a.health_score ?? 0,
              a.delivery_score ?? 0,
              a.momentum_score ?? 0,
              a.quality_score ?? 0,
              a.collaboration_score ?? 0,
              a.completion_probability ?? 0,
            ],
            borderColor: '#818cf8',
            backgroundColor: '#818cf820',
            borderWidth: 2,
            pointBackgroundColor: '#818cf8',
            pointBorderColor: '#fff',
            pointBorderWidth: 1,
            pointRadius: 4,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            r: {
              beginAtZero: true,
              max: 100,
              ticks: { color: '#64748b', backdropColor: 'transparent', font: { size: 10 } },
              grid: { color: '#1a254040' },
              angleLines: { color: '#1a254040' },
              pointLabels: { color: '#94a3b8', font: { size: 11, weight: '600' } },
            },
          },
        },
      });
    }

    // Feature breakdown bar chart
    const barCtx = document.getElementById('chart-features');
    if (barCtx && r.features) {
      const featureLabels = [];
      const featureValues = [];
      const featureColors = [];
      const palette = ['#818cf8', '#22d3ee', '#34d399', '#fbbf24', '#fb7185', '#c084fc'];
      let ci = 0;
      for (const [cat, metrics] of Object.entries(r.features)) {
        if (!metrics || typeof metrics !== 'object') continue;
        const color = palette[ci % palette.length];
        for (const [k, v] of Object.entries(metrics)) {
          if (typeof v === 'number') {
            featureLabels.push(k.replace(/_/g, ' '));
            featureValues.push(v);
            featureColors.push(color);
          }
        }
        ci++;
      }

      this.state.charts.features = new Chart(barCtx, {
        type: 'bar',
        data: {
          labels: featureLabels.slice(0, 12),
          datasets: [{
            data: featureValues.slice(0, 12),
            backgroundColor: featureColors.slice(0, 12).map(c => c + '60'),
            borderColor: featureColors.slice(0, 12),
            borderWidth: 1,
            borderRadius: 4,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          indexAxis: 'y',
          plugins: { legend: { display: false } },
          scales: {
            x: {
              ticks: { color: '#64748b', font: { size: 10 } },
              grid: { color: '#1a254020' },
            },
            y: {
              ticks: { color: '#94a3b8', font: { size: 10 } },
              grid: { display: false },
            },
          },
        },
      });
    }

    // Risk severity doughnut
    const doughnutCtx = document.getElementById('chart-risks');
    if (doughnutCtx) {
      const risks = r.identified_risks || [];
      const high = risks.filter(r => (r.severity ?? 0) >= 0.7).length;
      const med = risks.filter(r => (r.severity ?? 0) >= 0.4 && (r.severity ?? 0) < 0.7).length;
      const low = risks.filter(r => (r.severity ?? 0) < 0.4).length;

      this.state.charts.risks = new Chart(doughnutCtx, {
        type: 'doughnut',
        data: {
          labels: ['High', 'Medium', 'Low'],
          datasets: [{
            data: [high, med, low],
            backgroundColor: ['#fb718560', '#fbbf2460', '#34d39960'],
            borderColor: ['#fb7185', '#fbbf24', '#34d399'],
            borderWidth: 2,
          }],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: '65%',
          plugins: {
            legend: {
              position: 'bottom',
              labels: { color: '#94a3b8', font: { size: 11 }, padding: 16 },
            },
          },
        },
      });
    }
  }

  renderResultsPage(r) {
    const a = r.sprint_analysis || {};
    const rm = r.run_metrics || {};

    // Score summary on results page
    const el = document.getElementById('results-score-grid');
    if (el) {
      el.innerHTML = document.getElementById('score-grid').innerHTML;
    }

    // Risks
    document.getElementById('results-risk-source').innerHTML = sourceBadge(r.risk_source);
    const risks = Array.isArray(r.identified_risks) ? r.identified_risks : [];
    document.getElementById('results-risks').innerHTML = buildRisksHtml(
      risks,
      'No risks identified.'
    );

    // Recommendations
    const recs = Array.isArray(r.recommendations) ? r.recommendations : [];
    const resultsRecSource = document.getElementById('results-rec-source');
    if (resultsRecSource) resultsRecSource.innerHTML = sourceBadge(r.recommendation_source);
    document.getElementById('results-recommendations').innerHTML = buildRecommendationsHtml(
      recs,
      'No recommendations generated. Run an analysis first.'
    );

    // Narrative
    const nar = r.narrative_explanation || 'No narrative generated.';
    document.getElementById('results-narrative').innerHTML = renderNarrativeMarkdown(nar);

    // RAG panel
    document.getElementById('results-rag').innerHTML = buildRagHtml(r);

    // Execution logs
    const eLogs = r.execution_logs || [];
    const errs = r.errors || [];
    document.getElementById('results-exec-logs').innerHTML =
      eLogs.map(l => `<div>${l}</div>`).join('') +
      (errs.length ? '<div style="color:var(--rose);margin-top:.3rem">── Errors ──</div>' : '') +
      errs.map(e => `<div style="color:#fda4af">⚠ ${e}</div>`).join('');
  }

  renderDependenciesPage(r) {
    document.getElementById('dep-graph-content').innerHTML = buildDependenciesHtml(r);
  }

  renderRecommendationsPage(r) {
    document.getElementById('recs-source-badge').innerHTML = sourceBadge(r.recommendation_source);
    const recs = r.recommendations || [];
    document.getElementById('recs-list').innerHTML = buildRecommendationsHtml(
      recs,
      'No recommendations generated. Run an analysis first.'
    );
  }
}
