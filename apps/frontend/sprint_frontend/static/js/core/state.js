/* Application state and its localStorage persistence. */

/**
 * Single mutable state tree for the whole UI. The shape is unchanged from
 * the original object literal; `AppState` stays a global because inline
 * handlers in rendered HTML read it.
 */
class AppStateModel {
  constructor() {
    this.currentPage = 'dashboard';
    this.inputMode = 'json';
    this.lastResult = null;
    this.isRunning = false;
    this.sprintFiles = [];
    this.organizationIndex = [];
    this.selectedOrganization = '';
    this.selectedRunId = '';
    this.selectedOrgRuns = [];
    this.comparisonSelection = [];
    this.comparisonResults = [];
    this.timeline = {
      org: '',
      runs: [],
      currentIndex: 0,
      playing: false,
      timer: null,
      runDetailsCache: {},
    };
    this.alerts = [];
    this.filters = { ...DEFAULT_VIEW_FILTERS };
    this.filterPresets = {};
    this.runNotes = {};
    this.teamAnnotations = {};
    this.drilldown = {
      query: '',
      sortKey: DRILLDOWN_DEFAULT_SORT.key,
      sortDir: DRILLDOWN_DEFAULT_SORT.direction,
    };
    this.evidenceScorecard = null;
    this.deepLink = {
      isApplying: false,
      pendingRunId: '',
    };
    this.commandPalette = {
      open: false,
      query: '',
      selectedIndex: 0,
      commands: [],
    };
    this.keyboard = {
      cardFocusIndex: -1,
    };
    this.settings = {
      autoRefresh: false,
      refreshInterval: 30,
      evalMode: 'resilient',
      showRawJson: false,
      theme: 'dark',
    };
    this.ingestion = {
      running: false,
    };
    this.charts = {};
    this.dashboardCharts = {};
    this.models = {
      available: [],
      current: null,
      selected: null,
    };
  }

  loadPersistedViewState() {
    const active = safeJsonParse(localStorage.getItem(STORAGE_KEYS.activeFilters), {});
    const presets = safeJsonParse(localStorage.getItem(STORAGE_KEYS.filterPresets), {});
    const notes = safeJsonParse(localStorage.getItem(STORAGE_KEYS.runNotes), {});
    const annotations = safeJsonParse(localStorage.getItem(STORAGE_KEYS.teamAnnotations), {});

    this.filters = { ...DEFAULT_VIEW_FILTERS, ...normalizeFilterModel(active) };
    this.filterPresets = presets && typeof presets === 'object' ? presets : {};
    this.runNotes = notes && typeof notes === 'object' ? notes : {};
    this.teamAnnotations = annotations && typeof annotations === 'object' ? annotations : {};
  }

  persistActiveFilters() {
    localStorage.setItem(STORAGE_KEYS.activeFilters, JSON.stringify(this.filters));
  }

  persistFilterPresets() {
    localStorage.setItem(STORAGE_KEYS.filterPresets, JSON.stringify(this.filterPresets));
  }

  persistRunNotes() {
    localStorage.setItem(STORAGE_KEYS.runNotes, JSON.stringify(this.runNotes));
  }

  persistTeamAnnotations() {
    localStorage.setItem(STORAGE_KEYS.teamAnnotations, JSON.stringify(this.teamAnnotations));
  }
}

// Global on purpose: rendered inline handlers reference `AppState.selectedOrganization`.
const AppState = new AppStateModel();

/**
 * Base for every controller/view: gives access to the shared state, the API
 * client and sibling components through the owning `App`.
 */
class AppComponent {
  constructor(app) {
    this.app = app;
    this.state = app.state;
    this.api = app.api;
  }
}
