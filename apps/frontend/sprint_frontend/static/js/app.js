/* ═══════════════════════════════════════════════════════════════════════
   Sprint Intelligence — Frontend Application (bootstrap)

   Load order (see index.html): core/constants → core/format → core/dom →
   core/state → core/api → render/* → controllers/* → views/* → app.js
   ═══════════════════════════════════════════════════════════════════════ */

/** Composition root: builds every controller/view and runs startup. */
class App {
  constructor(state, api) {
    this.state = state;
    this.api = api;

    this.theme = new ThemeController(this);
    this.nav = new NavigationController(this);
    this.deepLink = new DeepLinkService(this);
    this.palette = new CommandPalette(this);
    this.keyboard = new KeyboardController(this);
    this.orgs = new OrganizationController(this);
    this.filters = new FilterController(this);
    this.comparison = new ComparisonController(this);
    this.timeline = new TimelineController(this);
    this.experiment = new ExperimentLog(this);
    this.exporter = new ExportService(this);
    this.analysis = new AnalysisView(this);
    this.results = new ResultsView(this);
    this.dashboard = new DashboardView(this);
    this.drawer = new ExplainabilityDrawer(this);
    this.ingestion = new IngestionView(this);
    this.settings = new SettingsView(this);
  }

  async init() {
    this.theme.initTheme();
    this.state.loadPersistedViewState();
    const restoredState = this.deepLink.applyDeepLinkStateFromUrl();
    if (!restoredState) {
      this.state.currentPage = 'analyze';
    }

    this.analysis.setInputMode(this.state.inputMode);
    this.nav.navigateTo(this.state.currentPage || 'analyze');
    this.analysis.loadSprintFiles();
    await this.settings.loadAvailableModels();

    await this.orgs.refreshOrganizationIndex();
    if (this.state.deepLink.pendingRunId && this.state.selectedOrganization) {
      await this.orgs.retrieveOrganizationResult(this.state.deepLink.pendingRunId, { navigate: false, silent: true });
      this.state.deepLink.pendingRunId = '';
    }

    this.state.deepLink.isApplying = false;
    this.deepLink.syncDeepLinkState();

    this.settings.checkHealth();
    this.ingestion.onSyntheticStepChange();
    this.keyboard.bindSidebarKeyboardNavigation();
    document.addEventListener('keydown', event => this.keyboard.handleGlobalKeyboardShortcuts(event));
    setInterval(() => this.settings.checkHealth(), 30000);
  }
}

const app = new App(AppState, new ApiClient());

// ═══════════════════════════════════════════════════════════════
// Global entry points for inline `on*=` handlers (index.html and
// HTML rendered by the views). Thin wrappers only.
// ═══════════════════════════════════════════════════════════════

// Shell
function toggleTheme(forceTheme) { return app.theme.toggleTheme(forceTheme); }
function navigateTo(page) { return app.nav.navigateTo(page); }
function toggleAccordion(id) { return app.nav.toggleAccordion(id); }
function copyDashboardDeepLink() { return app.deepLink.copyDashboardDeepLink(); }
function openCommandPalette() { return app.palette.openCommandPalette(); }
function closeCommandPalette() { return app.palette.closeCommandPalette(); }
function onCommandSearchInput(value) { return app.palette.onCommandSearchInput(value); }
function onCommandSearchKeydown(event) { return app.palette.onCommandSearchKeydown(event); }
function executeCommandFromPalette(index) { return app.palette.executeCommandFromPalette(index); }

// Organizations, filters, comparison, timeline
function refreshOrganizationIndex() { return app.orgs.refreshOrganizationIndex(); }
function loadOrganizationHistory(orgName, options) { return app.orgs.loadOrganizationHistory(orgName, options); }
function onOrganizationChange(orgName) { return app.orgs.onOrganizationChange(orgName); }
function retrieveOrganizationResult(runId, options) { return app.orgs.retrieveOrganizationResult(runId, options); }
function retrieveLatestShortcut() { return app.orgs.retrieveLatestShortcut(); }
function applyViewFiltersFromControls() { return app.filters.applyViewFiltersFromControls(); }
function resetViewFilters() { return app.filters.resetViewFilters(); }
function saveCurrentFilterPreset() { return app.filters.saveCurrentFilterPreset(); }
function applyFilterPreset(name) { return app.filters.applyFilterPreset(name); }
function deleteFilterPreset(name) { return app.filters.deleteFilterPreset(name); }
function toggleOrgForComparison(orgName, checked) { return app.comparison.toggleOrgForComparison(orgName, checked); }
function loadMultiOrgComparison() { return app.comparison.loadMultiOrgComparison(); }
function setTimelineRunIndex(nextIndex) { return app.timeline.setTimelineRunIndex(nextIndex); }
function toggleTimelinePlayback() { return app.timeline.toggleTimelinePlayback(); }

// Experiment log and export
function saveExperimentNotes() { return app.experiment.saveExperimentNotes(); }
function saveTeamAnnotation() { return app.experiment.saveTeamAnnotation(); }
function deleteTeamAnnotation(annotationId) { return app.experiment.deleteTeamAnnotation(annotationId); }
function exportCurrentRun(format) { return app.exporter.exportCurrentRun(format); }

// Sprint Analysis tab
function setInputMode(mode) { return app.analysis.setInputMode(mode); }
function loadSampleShortcut() { return app.analysis.loadSampleShortcut(); }
function startNewRunShortcut() { return app.analysis.startNewRunShortcut(); }
function loadSprintFile(filename, chipElement) { return app.analysis.loadSprintFile(filename, chipElement); }
function handleFileUpload(input) { return app.analysis.handleFileUpload(input); }
function formatJson() { return app.analysis.formatJson(); }
function clearJson() { return app.analysis.clearJson(); }
function loadExampleSprintInput() { return app.analysis.loadExampleSprintInput(); }
function runAnalysis(mode) { return app.analysis.runAnalysis(mode); }

// Dashboard and explainability
function renderDashboard() { return app.dashboard.renderDashboard(); }
function setDrilldownSearch(value) { return app.dashboard.setDrilldownSearch(value); }
function setDrilldownSort(key) { return app.dashboard.setDrilldownSort(key); }
function showAlertEvidence(alertId) { return app.drawer.showAlertEvidence(alertId); }
function openExplainabilityDrawer(mode, payload) { return app.drawer.openExplainabilityDrawer(mode, payload); }
function closeExplainabilityDrawer() { return app.drawer.closeExplainabilityDrawer(); }

// Ingestion and settings tabs
function runOrgPipelineIngestion() { return app.ingestion.runOrgPipelineIngestion(); }
function clearIngestionOutput() { return app.ingestion.clearIngestionOutput(); }
function onSyntheticStepChange() { return app.ingestion.onSyntheticStepChange(); }
function toggleAutoRefresh(checked) { return app.settings.toggleAutoRefresh(checked); }

document.addEventListener('DOMContentLoaded', () => app.init());
