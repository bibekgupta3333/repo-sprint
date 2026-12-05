/* Organization history, saved-view filters and multi-org comparison. */

/** Organization index, run history and loading a recorded result. */
class OrganizationController extends AppComponent {
  getFilteredOrgRuns() {
    return filterOrgRuns(this.state.selectedOrgRuns, this.state.filters);
  }

  syncTimelineFromFilters(orgChanged = false) {
    const filteredRuns = this.getFilteredOrgRuns();
    this.state.timeline.runs = [...filteredRuns].reverse();

    if (this.state.timeline.runs.length === 0) {
      this.state.timeline.currentIndex = 0;
      return filteredRuns;
    }

    if (orgChanged) {
      this.state.timeline.currentIndex = this.state.timeline.runs.length - 1;
    } else {
      this.state.timeline.currentIndex = Math.min(
        this.state.timeline.currentIndex,
        this.state.timeline.runs.length - 1,
      );
    }

    return filteredRuns;
  }

  getCurrentRunMeta() {
    const timelineMeta = this.app.timeline.getTimelineCurrentRunMeta();
    if (timelineMeta && timelineMeta.run_id) return timelineMeta;
    if (!this.state.selectedRunId) return null;
    return this.state.selectedOrgRuns.find(item => item.run_id === this.state.selectedRunId) || null;
  }

  getRunStorageKey() {
    const organization = this.state.selectedOrganization || this.state.filters.organization || 'unknown-org';
    const runMeta = this.getCurrentRunMeta();
    const runId = this.state.selectedRunId || runMeta?.run_id || 'latest';
    return `${organization}::${runId}`;
  }

  async refreshOrganizationIndex() {
    try {
      const resp = await this.api.listOrganizations();
      if (!resp.ok) return;

      const data = await resp.json();
      this.state.organizationIndex = data.organizations || [];

      if (this.state.organizationIndex.length === 0) {
        this.state.selectedOrganization = '';
        this.state.selectedOrgRuns = [];
        this.state.filters.organization = '';
        this.state.comparisonSelection = [];
        this.state.comparisonResults = [];
        this.state.alerts = [];
        this.state.timeline.org = '';
        this.state.timeline.runs = [];
        this.state.timeline.currentIndex = 0;
        this.state.timeline.runDetailsCache = {};
        this.app.timeline.stopTimelinePlayback();
        this.state.persistActiveFilters();
        return;
      }

      const orgSet = new Set(this.state.organizationIndex.map(item => item.organization));
      this.state.comparisonSelection = this.state.comparisonSelection.filter(org => orgSet.has(org));
      if (this.state.comparisonSelection.length === 0) {
        this.state.comparisonSelection = this.state.organizationIndex
          .slice(0, Math.min(2, this.state.organizationIndex.length))
          .map(item => item.organization);
      }

      const filterOrgExists = this.state.filters.organization && orgSet.has(this.state.filters.organization);
      if (filterOrgExists) {
        this.state.selectedOrganization = this.state.filters.organization;
      } else if (!orgSet.has(this.state.selectedOrganization)) {
        this.state.selectedOrganization = this.state.organizationIndex[0].organization;
      }

      if (!this.state.filters.organization || !orgSet.has(this.state.filters.organization)) {
        this.state.filters.organization = this.state.selectedOrganization;
        this.state.persistActiveFilters();
      }

      await this.loadOrganizationHistory(this.state.selectedOrganization);

      if (this.state.deepLink.pendingRunId) {
        const pendingRunId = this.state.deepLink.pendingRunId;
        const exists = this.state.selectedOrgRuns.some(run => run.run_id === pendingRunId);
        if (exists) {
          await this.retrieveOrganizationResult(pendingRunId, { navigate: false, silent: true });
        }
        this.state.deepLink.pendingRunId = '';
        this.state.deepLink.isApplying = false;
        this.app.deepLink.syncDeepLinkState();
      }
    } catch (err) {
      console.warn('Could not load organization index', err);
      this.state.deepLink.isApplying = false;
    }
  }

  async loadOrganizationHistory(orgName, options = {}) {
    const { rerender = false } = options;
    if (!orgName) {
      this.state.selectedOrgRuns = [];
      this.state.filters.organization = '';
      this.state.timeline.org = '';
      this.state.timeline.runs = [];
      this.state.timeline.currentIndex = 0;
      this.state.timeline.runDetailsCache = {};
      this.app.timeline.stopTimelinePlayback();
      return;
    }

    const orgChanged = this.state.timeline.org !== orgName;

    try {
      const resp = await this.api.getOrganizationHistory(orgName);
      if (!resp.ok) {
        this.state.selectedOrgRuns = [];
        this.state.timeline.org = orgName;
        this.state.timeline.runs = [];
        this.state.timeline.currentIndex = 0;
        if (orgChanged) {
          this.state.timeline.runDetailsCache = {};
        }
        this.app.timeline.stopTimelinePlayback();
        this.state.alerts = [];
        return;
      }

      const data = await resp.json();
      this.state.selectedOrgRuns = data.runs || [];

      if (orgChanged) {
        this.state.timeline.runDetailsCache = {};
        this.app.timeline.stopTimelinePlayback();
      }

      this.state.timeline.org = orgName;
      this.state.filters.organization = orgName;
      this.state.persistActiveFilters();

      const filteredRuns = this.syncTimelineFromFilters(orgChanged);

      if (this.state.selectedRunId) {
        const selectedIndex = this.state.timeline.runs.findIndex(run => run.run_id === this.state.selectedRunId);
        if (selectedIndex >= 0) {
          this.state.timeline.currentIndex = selectedIndex;
        }
      }

      if (!filteredRuns.length) {
        this.state.alerts = [];
      }

      await this.app.timeline.hydrateTimelineDetailsWindow(10);
      await this.app.timeline.hydrateTimelineDetailsForCurrent();
      this.app.timeline.derivePredictiveAlerts();
      this.app.deepLink.syncDeepLinkState();

      if (rerender && this.state.currentPage === 'dashboard') {
        this.app.dashboard.renderDashboard();
      }
    } catch (err) {
      console.warn('Could not load org history', err);
      this.state.selectedOrgRuns = [];
      this.state.alerts = [];
    }
  }

  async onOrganizationChange(orgName) {
    this.state.selectedOrganization = orgName;
    this.state.selectedRunId = '';
    this.state.filters.organization = orgName;
    this.state.persistActiveFilters();
    this.app.deepLink.syncDeepLinkState();
    await this.loadOrganizationHistory(orgName, { rerender: true });
  }

  async retrieveOrganizationResult(runId = '', options = {}) {
    const { navigate = true, silent = false } = options;
    const selectedOrg = this.state.selectedOrganization || document.getElementById('org-select')?.value || '';
    if (!selectedOrg) {
      showToast('Select an organization first', 'info');
      return;
    }

    try {
      const resp = await this.api.getOrganizationResult(selectedOrg, runId);
      const data = await resp.json();

      if (!resp.ok || data.error) {
        throw new Error(data.error || 'Could not retrieve organization result');
      }

      this.state.lastResult = data.result || null;
      this.state.selectedOrganization = data.organization || selectedOrg;
      this.state.filters.organization = this.state.selectedOrganization;
      this.state.selectedRunId = data.entry?.run_id || '';
      this.app.deepLink.syncDeepLinkState();

      if (!this.state.lastResult) {
        throw new Error('No result payload found for selected organization');
      }

      this.app.results.renderResults(this.state.lastResult);
      await this.loadOrganizationHistory(this.state.selectedOrganization);
      this.app.timeline.derivePredictiveAlerts();
      this.app.dashboard.renderDashboard();
      if (navigate) {
        this.app.nav.navigateTo('dashboard');
      }
      if (!silent) {
        showToast(`Loaded ${this.state.selectedOrganization} result`, 'success');
      }
    } catch (err) {
      if (!silent) {
        showToast(`Retrieve failed: ${err.message}`, 'error');
      }
    }
  }

  async retrieveLatestShortcut() {
    await this.refreshOrganizationIndex();
    if (!this.state.selectedOrganization) {
      showToast('No organization history available yet', 'info');
      return;
    }
    await this.retrieveOrganizationResult();
  }
}

/** Saved-view filters and named filter presets. */
class FilterController extends AppComponent {
  async applyViewFiltersFromControls() {
    const org = document.getElementById('view-filter-org')?.value || '';
    const dateRange = document.getElementById('view-filter-date')?.value || 'all';
    const riskThreshold = document.getElementById('view-filter-risk')?.value || 'all';
    const sourceMode = document.getElementById('view-filter-source')?.value || 'all';

    this.state.filters.organization = org;
    this.state.filters.dateRange = dateRange;
    this.state.filters.riskThreshold = riskThreshold;
    this.state.filters.sourceMode = sourceMode;

    this.state.persistActiveFilters();
    this.app.deepLink.syncDeepLinkState();

    if (org && org !== this.state.selectedOrganization) {
      this.state.selectedOrganization = org;
      this.state.selectedRunId = '';
      await this.app.orgs.loadOrganizationHistory(org, { rerender: true });
      showToast('Applied saved-view filters', 'success');
      return;
    }

    this.app.orgs.syncTimelineFromFilters(false);
    try {
      await this.app.timeline.hydrateTimelineDetailsForCurrent();
    } catch (err) {
      console.warn('Could not hydrate timeline after filter apply', err);
    }
    this.app.timeline.derivePredictiveAlerts();
    this.app.dashboard.renderDashboard();
    showToast('Applied saved-view filters', 'success');
  }

  resetViewFilters() {
    this.state.filters = {
      ...DEFAULT_VIEW_FILTERS,
      organization: this.state.selectedOrganization || '',
    };
    this.state.persistActiveFilters();
    this.app.deepLink.syncDeepLinkState();
    this.app.orgs.syncTimelineFromFilters(false);
    this.app.timeline.derivePredictiveAlerts();
    this.app.dashboard.renderDashboard();
    showToast('Filters reset', 'info');
  }

  saveCurrentFilterPreset() {
    const input = document.getElementById('preset-name-input');
    const presetName = input?.value.trim() || '';
    if (!presetName) {
      showToast('Provide a preset name first', 'info');
      return;
    }

    this.state.filterPresets[presetName] = {
      ...this.state.filters,
      organization: this.state.filters.organization || this.state.selectedOrganization || '',
      updatedAt: new Date().toISOString(),
    };

    this.state.persistFilterPresets();
    if (input) input.value = '';
    this.app.dashboard.renderDashboard();
    showToast(`Saved preset: ${presetName}`, 'success');
  }

  async applyFilterPreset(name) {
    const preset = this.state.filterPresets[name];
    if (!preset) {
      showToast('Preset not found', 'error');
      return;
    }

    this.state.filters = { ...DEFAULT_VIEW_FILTERS, ...normalizeFilterModel(preset) };
    this.state.persistActiveFilters();
    this.app.deepLink.syncDeepLinkState();

    if (this.state.filters.organization && this.state.filters.organization !== this.state.selectedOrganization) {
      this.state.selectedOrganization = this.state.filters.organization;
      this.state.selectedRunId = '';
      await this.app.orgs.loadOrganizationHistory(this.state.selectedOrganization, { rerender: true });
    } else {
      this.app.orgs.syncTimelineFromFilters(false);
      try {
        await this.app.timeline.hydrateTimelineDetailsForCurrent();
      } catch (err) {
        console.warn('Could not hydrate timeline after applying preset', err);
      }
      this.app.timeline.derivePredictiveAlerts();
      this.app.dashboard.renderDashboard();
    }

    showToast(`Applied preset: ${name}`, 'success');
  }

  deleteFilterPreset(name) {
    if (!this.state.filterPresets[name]) return;
    delete this.state.filterPresets[name];
    this.state.persistFilterPresets();
    this.app.dashboard.renderDashboard();
    showToast(`Deleted preset: ${name}`, 'info');
  }
}

/** Multi-organization comparison board data. */
class ComparisonController extends AppComponent {
  toggleOrgForComparison(orgName, checked) {
    const selected = new Set(this.state.comparisonSelection);
    if (checked) {
      if (selected.size >= 6) {
        showToast('You can compare at most 6 organizations', 'info');
        this.app.dashboard.renderDashboard();
        return;
      }
      selected.add(orgName);
    } else {
      selected.delete(orgName);
    }
    this.state.comparisonSelection = Array.from(selected);
    this.app.deepLink.syncDeepLinkState();
  }

  async loadMultiOrgComparison() {
    if (this.state.comparisonSelection.length < 2) {
      showToast('Select at least 2 organizations to compare', 'info');
      return;
    }

    const selected = this.state.comparisonSelection.slice(0, 6);
    const results = await Promise.all(selected.map(async orgName => {
      try {
        const resp = await this.api.getOrganizationResult(orgName);
        if (!resp.ok) return null;
        const payload = await resp.json();
        if (payload.error || !payload.result) return null;

        const analysis = payload.result.sprint_analysis || {};
        const rawConfidence = analysis.confidence_score;
        const confidence = typeof rawConfidence === 'number'
          ? (rawConfidence <= 1 ? rawConfidence * 100 : rawConfidence)
          : 0;

        return {
          organization: payload.organization || orgName,
          runId: payload.entry?.run_id || '',
          createdAt: payload.entry?.created_at || '',
          health: asNumber(analysis.health_score, NaN),
          completion: asNumber(analysis.completion_probability, NaN),
          riskCount: Array.isArray(payload.result.identified_risks)
            ? payload.result.identified_risks.length
            : asNumber(payload.entry?.summary?.risk_count, 0),
          confidence,
        };
      } catch (err) {
        console.warn('Failed comparison fetch for org', orgName, err);
        return null;
      }
    }));

    this.state.comparisonResults = results.filter(Boolean);
    this.app.timeline.derivePredictiveAlerts();
    this.app.deepLink.syncDeepLinkState();
    this.app.dashboard.renderDashboard();

    if (this.state.comparisonResults.length) {
      showToast(`Loaded comparison for ${this.state.comparisonResults.length} organizations`, 'success');
    } else {
      showToast('No comparison data available for selected organizations', 'error');
    }
  }
}
