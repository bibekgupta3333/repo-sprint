/* Timeline playback, cached run details and predictive alerts. */

/** Timeline playback over an organization's runs, run-detail cache and predictive alerts. */
class TimelineController extends AppComponent {
  stopTimelinePlayback() {
    if (this.state.timeline.timer) {
      clearInterval(this.state.timeline.timer);
      this.state.timeline.timer = null;
    }
    this.state.timeline.playing = false;
  }

  getTimelineCurrentRunMeta() {
    if (!this.state.timeline.runs.length) return null;
    return this.state.timeline.runs[this.state.timeline.currentIndex] || null;
  }

  getTimelinePreviousRunMeta() {
    if (!this.state.timeline.runs.length || this.state.timeline.currentIndex <= 0) return null;
    return this.state.timeline.runs[this.state.timeline.currentIndex - 1] || null;
  }

  getTimelineCachedResult(runMeta) {
    if (!runMeta || !runMeta.run_id) return null;
    return this.state.timeline.runDetailsCache[runMeta.run_id]?.result || null;
  }

  async ensureTimelineRunDetail(runMeta) {
    if (!runMeta || !runMeta.run_id || !this.state.timeline.org) return null;
    const cached = this.state.timeline.runDetailsCache[runMeta.run_id];
    if (cached) return cached;

    const resp = await this.api.getOrganizationResult(this.state.timeline.org, runMeta.run_id);
    if (!resp.ok) return null;

    const payload = await resp.json();
    if (!payload || payload.error) return null;

    this.state.timeline.runDetailsCache[runMeta.run_id] = payload;
    return payload;
  }

  async hydrateTimelineDetailsForCurrent() {
    const current = this.getTimelineCurrentRunMeta();
    const previous = this.getTimelinePreviousRunMeta();
    if (current) {
      await this.ensureTimelineRunDetail(current);
    }
    if (previous) {
      await this.ensureTimelineRunDetail(previous);
    }
  }

  async hydrateTimelineDetailsWindow(windowSize = 8) {
    if (!this.state.timeline.runs.length) return;
    const size = Math.max(2, windowSize);
    const runs = this.state.timeline.runs.slice(Math.max(0, this.state.timeline.runs.length - size));
    await Promise.all(runs.map(runMeta => this.ensureTimelineRunDetail(runMeta).catch(() => null)));
  }

  async setTimelineRunIndex(nextIndex) {
    if (!this.state.timeline.runs.length) return;
    const bounded = Math.max(0, Math.min(nextIndex, this.state.timeline.runs.length - 1));
    this.state.timeline.currentIndex = bounded;
    this.state.selectedRunId = this.getTimelineCurrentRunMeta()?.run_id || '';
    try {
      await this.hydrateTimelineDetailsForCurrent();
    } catch (err) {
      console.warn('Could not hydrate timeline run details', err);
    }
    this.derivePredictiveAlerts();
    this.app.deepLink.syncDeepLinkState();
    if (this.state.currentPage === 'dashboard') {
      this.app.dashboard.renderDashboard();
    }
  }

  toggleTimelinePlayback() {
    if (this.state.timeline.runs.length < 2) {
      showToast('Need at least 2 runs for timeline playback', 'info');
      return;
    }

    if (this.state.timeline.playing) {
      this.stopTimelinePlayback();
      this.app.dashboard.renderDashboard();
      return;
    }

    this.state.timeline.playing = true;
    this.state.timeline.timer = setInterval(() => {
      const next = (this.state.timeline.currentIndex + 1) % this.state.timeline.runs.length;
      this.setTimelineRunIndex(next).catch(() => {});
    }, 1900);
    this.app.dashboard.renderDashboard();
  }

  derivePredictiveAlerts() {
    const alerts = [];
    const currentMeta = this.getTimelineCurrentRunMeta();
    const previousMeta = this.getTimelinePreviousRunMeta();
    const currentResult = this.getTimelineCachedResult(currentMeta);
    const previousResult = this.getTimelineCachedResult(previousMeta);

    if (currentMeta && previousMeta) {
      const currentSummary = currentMeta.summary || {};
      const previousSummary = previousMeta.summary || {};

      if (typeof currentSummary.health_score === 'number' && typeof previousSummary.health_score === 'number') {
        const healthDrop = currentSummary.health_score - previousSummary.health_score;
        if (healthDrop <= -10) {
          alerts.push({
            id: 'alert-critical-drift',
            severity: 'high',
            title: 'Critical Drift Predicted',
            description: `Health has fallen ${Math.abs(healthDrop).toFixed(1)} points across consecutive runs.`,
            evidenceHint: 'Timeline delta and score-change factors show negative momentum.',
          });
        }
      }

      if (typeof currentSummary.risk_count === 'number' && typeof previousSummary.risk_count === 'number') {
        const riskSpike = currentSummary.risk_count - previousSummary.risk_count;
        if (riskSpike >= 2) {
          alerts.push({
            id: 'alert-stalled-spike',
            severity: riskSpike >= 4 ? 'high' : 'medium',
            title: 'Stalled Issues Spike',
            description: `Risk count rose by ${riskSpike}; probable blocker or review backlog accumulation.`,
            evidenceHint: 'Risk count growth and recent run risk composition.',
          });
        }
      }

      const currDep = asNumber(currentResult?.sprint_analysis?.dependency_risk_score, NaN);
      const prevDep = asNumber(previousResult?.sprint_analysis?.dependency_risk_score, NaN);
      if (Number.isFinite(currDep) && Number.isFinite(prevDep)) {
        const depRise = currDep - prevDep;
        if (depRise >= 10) {
          alerts.push({
            id: 'alert-dependency-risk',
            severity: depRise >= 18 ? 'high' : 'medium',
            title: 'Rising Dependency Risk',
            description: `Dependency risk increased by ${depRise.toFixed(1)} points over the previous run.`,
            evidenceHint: 'Dependency propagation trend in sprint analysis.',
          });
        }
      }
    }

    if (currentResult?.sprint_analysis && typeof currentResult.sprint_analysis.confidence_score === 'number') {
      const confidencePct = currentResult.sprint_analysis.confidence_score <= 1
        ? currentResult.sprint_analysis.confidence_score * 100
        : currentResult.sprint_analysis.confidence_score;
      if (confidencePct < 45) {
        alerts.push({
          id: 'alert-low-confidence',
          severity: 'medium',
          title: 'Low Confidence Forecast',
          description: `Current prediction confidence is ${confidencePct.toFixed(1)}%, so forecast volatility is elevated.`,
          evidenceHint: 'Confidence score and evidence density for the latest run.',
        });
      }
    }

    if (this.state.comparisonResults.length >= 2) {
      const healthValues = this.state.comparisonResults
        .map(item => item.health)
        .filter(v => Number.isFinite(v));
      if (healthValues.length >= 2) {
        const avgHealth = healthValues.reduce((a, b) => a + b, 0) / healthValues.length;
        const focusOrg = this.state.comparisonResults.find(item => item.organization === this.state.timeline.org)
          || this.state.comparisonResults[0];
        if (focusOrg && Number.isFinite(focusOrg.health) && focusOrg.health <= avgHealth - 12) {
          alerts.push({
            id: 'alert-cross-org-outlier',
            severity: 'medium',
            title: 'Cross-Org Performance Outlier',
            description: `${focusOrg.organization} trails multi-org mean by ${(avgHealth - focusOrg.health).toFixed(1)} points.`,
            evidenceHint: 'Comparison board variance against cohort mean.',
          });
        }
      }
    }

    this.state.alerts = alerts;
  }

  getPreviousResultForCurrentRun() {
    const previousMeta = this.getTimelinePreviousRunMeta();
    const previousResult = this.getTimelineCachedResult(previousMeta);
    if (previousResult) return previousResult;

    const timelineRuns = this.state.timeline.runs;
    if (!timelineRuns.length) return null;

    const activeRunId = this.state.selectedRunId || this.getTimelineCurrentRunMeta()?.run_id || '';
    if (!activeRunId) return null;

    const currentIndex = timelineRuns.findIndex(item => item.run_id === activeRunId);
    if (currentIndex > 0) {
      return this.getTimelineCachedResult(timelineRuns[currentIndex - 1]);
    }

    return null;
  }

  buildMetricDrilldownRows(resultPayload) {
    const currentRows = flattenFeatureMetrics(resultPayload);
    if (!currentRows.length) return [];

    const previousResult = this.getPreviousResultForCurrentRun();
    const previousRows = flattenFeatureMetrics(previousResult);
    const previousMap = new Map(previousRows.map(item => [item.key, item.value]));

    const distributionMap = {};
    this.state.timeline.runs.forEach(meta => {
      const result = this.getTimelineCachedResult(meta);
      if (!result) return;
      flattenFeatureMetrics(result).forEach(row => {
        if (!Array.isArray(distributionMap[row.key])) {
          distributionMap[row.key] = [];
        }
        distributionMap[row.key].push(row.value);
      });
    });

    currentRows.forEach(row => {
      if (!Array.isArray(distributionMap[row.key])) {
        distributionMap[row.key] = [row.value];
      }
    });

    return currentRows.map(row => {
      const previousValue = previousMap.has(row.key) ? previousMap.get(row.key) : NaN;
      const delta = Number.isFinite(previousValue) ? row.value - previousValue : NaN;
      const sigma = stddev(distributionMap[row.key] || []);
      const zDelta = Number.isFinite(delta) && Number.isFinite(sigma) && sigma > 0
        ? delta / sigma
        : NaN;

      return {
        ...row,
        previousValue,
        delta,
        zDelta,
        sampleSize: (distributionMap[row.key] || []).length,
      };
    });
  }

  computeEvidenceScorecard() {
    const points = [];

    this.state.timeline.runs.forEach(meta => {
      const payload = this.getTimelineCachedResult(meta);
      if (!payload) return;

      const runMetrics = payload.run_metrics || {};
      const citationQuality = runMetrics.citation_quality || {};
      const citationScore = asNumber(citationQuality.score, NaN);
      const totalCitations = asNumber(citationQuality.total_citations, NaN);
      const nonEmptyCitations = asNumber(citationQuality.non_empty_citations, NaN);
      const coverage = Number.isFinite(totalCitations) && totalCitations > 0
        ? (nonEmptyCitations / totalCitations) * 100
        : NaN;

      points.push({
        runId: meta.run_id,
        createdAt: meta.created_at,
        citationScore,
        coverage,
        reliability: computeSourceReliabilityScore(runMetrics.source_breakdown || {}),
      });
    });

    if (!points.length && this.state.lastResult) {
      const runMetrics = this.state.lastResult.run_metrics || {};
      const citationQuality = runMetrics.citation_quality || {};
      const totalCitations = asNumber(citationQuality.total_citations, NaN);
      const nonEmptyCitations = asNumber(citationQuality.non_empty_citations, NaN);
      const coverage = Number.isFinite(totalCitations) && totalCitations > 0
        ? (nonEmptyCitations / totalCitations) * 100
        : NaN;

      points.push({
        runId: this.state.selectedRunId || 'current',
        createdAt: new Date().toISOString(),
        citationScore: asNumber(citationQuality.score, NaN),
        coverage,
        reliability: computeSourceReliabilityScore(runMetrics.source_breakdown || {}),
      });
    }

    if (!points.length) {
      return {
        points: [],
        current: null,
        previous: null,
        citationDelta: NaN,
        reliabilityDelta: NaN,
        coverageDelta: NaN,
      };
    }

    const activeRunId = this.state.selectedRunId || this.getTimelineCurrentRunMeta()?.run_id || '';
    let currentIndex = points.length - 1;
    if (activeRunId) {
      const matched = points.findIndex(point => point.runId === activeRunId);
      if (matched >= 0) currentIndex = matched;
    }

    const current = points[currentIndex] || points[points.length - 1];
    const previous = currentIndex > 0 ? points[currentIndex - 1] : null;

    return {
      points,
      current,
      previous,
      citationDelta: current && previous ? current.citationScore - previous.citationScore : NaN,
      reliabilityDelta: current && previous ? current.reliability - previous.reliability : NaN,
      coverageDelta: current && previous ? current.coverage - previous.coverage : NaN,
    };
  }
}
