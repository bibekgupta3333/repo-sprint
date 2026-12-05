/* Application shell: theme, navigation, deep links, command palette, keyboard. */

/** Light/dark theme: reads the stored preference, applies it and syncs the toggles. */
class ThemeController extends AppComponent {
  getStoredTheme() {
    try {
      const storedTheme = localStorage.getItem(STORAGE_KEYS.theme);
      if (storedTheme === 'light' || storedTheme === 'dark') {
        return storedTheme;
      }
    } catch (_) {
      // Ignore localStorage access errors.
    }
    return '';
  }

  getSystemThemePreference() {
    if (window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches) {
      return 'light';
    }
    return 'dark';
  }

  updateThemeControls(theme) {
    const toggleButton = document.getElementById('theme-toggle-btn');
    if (toggleButton) {
      const label = theme === 'light' ? '☀️ Light' : '🌙 Dark';
      toggleButton.textContent = label;
      toggleButton.setAttribute('title', `Switch to ${theme === 'light' ? 'dark' : 'light'} mode`);
      toggleButton.setAttribute('aria-label', `Current theme: ${theme}. Click to switch theme`);
      toggleButton.setAttribute('aria-pressed', theme === 'light' ? 'true' : 'false');
    }

    const toggleSwitch = document.getElementById('theme-toggle-switch');
    if (toggleSwitch) {
      toggleSwitch.checked = theme === 'light';
    }
  }

  applyTheme(theme, options = {}) {
    const { persist = true, notify = false } = options;
    const normalizedTheme = theme === 'light' ? 'light' : 'dark';

    document.documentElement.setAttribute('data-theme', normalizedTheme);
    document.documentElement.style.colorScheme = normalizedTheme;
    this.state.settings.theme = normalizedTheme;

    if (persist) {
      try {
        localStorage.setItem(STORAGE_KEYS.theme, normalizedTheme);
      } catch (_) {
        // Ignore localStorage access errors.
      }
    }

    this.updateThemeControls(normalizedTheme);

    if (notify) {
      showToast(`${normalizedTheme === 'light' ? 'Light' : 'Dark'} mode enabled`, 'info');
    }
  }

  initTheme() {
    const domTheme = document.documentElement.getAttribute('data-theme');
    const initialTheme = (domTheme === 'light' || domTheme === 'dark')
      ? domTheme
      : (this.getStoredTheme() || this.getSystemThemePreference());

    this.applyTheme(initialTheme, { persist: false, notify: false });
  }

  toggleTheme(forceTheme = '') {
    const nextTheme = (forceTheme === 'light' || forceTheme === 'dark')
      ? forceTheme
      : (this.state.settings.theme === 'light' ? 'dark' : 'light');

    this.applyTheme(nextTheme, { persist: true, notify: true });
  }
}

/** Switches page views, updates the header and shows empty states. */
class NavigationController extends AppComponent {
  navigateTo(page) {
    this.state.currentPage = page;

    // Update nav
    document.querySelectorAll('.nav-item').forEach(el => {
      el.classList.toggle('active', el.dataset.page === page);
    });

    // Update page views
    document.querySelectorAll('.page-view').forEach(el => {
      el.classList.toggle('active', el.id === `page-${page}`);
    });

    // Update header
    const titles = {
      dashboard:      ['Dashboard',        'Multi-agent sprint intelligence overview'],
      analyze:        ['Sprint Analysis',  'Configure and run agent inference pipeline'],
      results:        ['Analysis Results', 'Detailed breakdown of sprint health assessment'],
      dependencies:   ['Dependencies',     'Cross-repository dependency intelligence'],
      recommendations:['Interventions',    'AI-generated actionable recommendations'],
      ingestion:      ['Ingestion',        'Run organization data ingestion pipeline from dashboard'],
      settings:       ['Settings',         'System configuration and preferences'],
      about:          ['About System',     'Architecture, orchestration, and pipeline details'],
    };
    const [title, desc] = titles[page] || ['Sprint Intelligence', ''];
    document.getElementById('page-title').textContent = title;
    document.getElementById('page-desc').textContent = desc;

    if (!this.state.lastResult) {
      this.renderContextualEmptyState(page);
    }

    setTimeout(() => this.app.keyboard.refreshFocusableCards(), 0);
    this.app.deepLink.syncDeepLinkState();
  }

  renderContextualEmptyState(page) {
    if (page === 'results') {
      const scoreGrid = document.getElementById('results-score-grid');
      if (scoreGrid) {
        scoreGrid.innerHTML = `
        <div class="card" style="grid-column:1/-1;text-align:center;padding:1.2rem">
          <div style="font-size:1.1rem;font-weight:700">No Results Yet</div>
          <div style="font-size:.74rem;color:var(--text-muted);margin:.3rem 0 .8rem">Run or retrieve a sprint to populate health scores and logs.</div>
          ${buildShortcutActionsHtml()}
        </div>
      `;
      }
    }

    if (page === 'dependencies') {
      const dep = document.getElementById('dep-graph-content');
      if (dep) {
        dep.innerHTML = `
        <div class="org-empty">
          <div style="font-size:.78rem;font-weight:600;margin-bottom:.25rem">No Dependency Graph Available</div>
          <div style="margin-bottom:.55rem">Run analysis or retrieve latest organization context to inspect dependency edges.</div>
          ${buildShortcutActionsHtml()}
        </div>
      `;
      }
    }

    if (page === 'recommendations') {
      const recs = document.getElementById('recs-list');
      if (recs) {
        recs.innerHTML = `
        <div class="card" style="text-align:center;padding:1.2rem">
          <div style="font-size:1.1rem;font-weight:700">No Recommendations Yet</div>
          <div style="font-size:.74rem;color:var(--text-muted);margin:.3rem 0 .8rem">Generate or load an inference run to view interventions and evidence.</div>
          ${buildShortcutActionsHtml()}
        </div>
      `;
      }
    }
  }

  toggleAccordion(id) {
    const toggle = document.querySelector(`[data-acc="${id}"]`);
    const body = document.getElementById(id);
    toggle.classList.toggle('open');
    body.classList.toggle('open');
  }
}

/** Mirrors page/org/run/filter state into the URL and restores it on load. */
class DeepLinkService extends AppComponent {
  buildShareStateParams() {
    const params = new URLSearchParams();
    params.set('page', this.state.currentPage || 'dashboard');

    const org = this.state.selectedOrganization || this.state.filters.organization;
    if (org) params.set('org', org);

    if (this.state.selectedRunId) params.set('run', this.state.selectedRunId);
    if (this.state.inputMode !== 'json') params.set('input', this.state.inputMode);

    if (this.state.filters.dateRange !== DEFAULT_VIEW_FILTERS.dateRange) {
      params.set('date', this.state.filters.dateRange);
    }
    if (this.state.filters.riskThreshold !== DEFAULT_VIEW_FILTERS.riskThreshold) {
      params.set('risk', this.state.filters.riskThreshold);
    }
    if (this.state.filters.sourceMode !== DEFAULT_VIEW_FILTERS.sourceMode) {
      params.set('source', this.state.filters.sourceMode);
    }

    if (this.state.comparisonSelection.length) {
      params.set('compare', this.state.comparisonSelection.slice(0, 6).join(','));
    }

    return params;
  }

  buildShareableDashboardUrl() {
    const url = new URL(window.location.href);
    url.search = this.buildShareStateParams().toString();
    return url.toString();
  }

  syncDeepLinkState() {
    if (this.state.deepLink.isApplying) return;
    const params = this.buildShareStateParams();
    const nextQuery = params.toString();
    const nextUrl = `${window.location.pathname}${nextQuery ? `?${nextQuery}` : ''}`;
    const current = `${window.location.pathname}${window.location.search}`;
    if (current !== nextUrl) {
      window.history.replaceState({}, '', nextUrl);
    }
  }

  applyDeepLinkStateFromUrl() {
    const params = new URLSearchParams(window.location.search);
    if (!params.toString()) return false;

    this.state.deepLink.isApplying = true;

    const page = params.get('page');
    if (page && DASHBOARD_PAGES.includes(page)) {
      this.state.currentPage = page;
    }

    const inputMode = params.get('input');
    if (inputMode === 'json' || inputMode === 'query') {
      this.state.inputMode = inputMode;
    }

    const org = params.get('org');
    if (org) {
      this.state.selectedOrganization = org;
      this.state.filters.organization = org;
    }

    const runId = params.get('run');
    if (runId) {
      this.state.selectedRunId = runId;
      this.state.deepLink.pendingRunId = runId;
    }

    const dateRange = params.get('date');
    if (dateRange) this.state.filters.dateRange = dateRange;

    const riskThreshold = params.get('risk');
    if (riskThreshold) this.state.filters.riskThreshold = riskThreshold;

    const sourceMode = params.get('source');
    if (sourceMode) this.state.filters.sourceMode = sourceMode;

    const compare = params.get('compare');
    if (compare) {
      this.state.comparisonSelection = compare
        .split(',')
        .map(item => item.trim())
        .filter(Boolean)
        .slice(0, 6);
    }

    return true;
  }

  async copyDashboardDeepLink() {
    const url = this.buildShareableDashboardUrl();
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(url);
      } else {
        const textarea = document.createElement('textarea');
        textarea.value = url;
        document.body.appendChild(textarea);
        textarea.select();
        document.execCommand('copy');
        textarea.remove();
      }
      showToast('Shared dashboard link copied', 'success');
    } catch (err) {
      showToast(`Could not copy link: ${err.message}`, 'error');
    }
  }
}

/** Ctrl/Cmd+K command palette: command list, filtering and execution. */
class CommandPalette extends AppComponent {
  getCommandActions() {
    return [
      {
        id: 'cmd-run-analysis',
        title: 'Run Inference (Current Input)',
        meta: 'Analyze sprint using current input mode and form values.',
        keyHint: 'Alt+2',
        run: () => {
          this.app.nav.navigateTo('analyze');
          this.app.analysis.runAnalysis('live');
        },
      },
      {
        id: 'cmd-load-latest-org',
        title: 'Load Latest Organization Result',
        meta: this.state.selectedOrganization
          ? `Current org: ${this.state.selectedOrganization}`
          : 'No organization selected yet.',
        keyHint: 'Org',
        disabled: !this.state.selectedOrganization,
        run: () => this.app.orgs.retrieveLatestShortcut(),
      },
      {
        id: 'cmd-open-dependencies',
        title: 'Open Dependencies Page',
        meta: 'Navigate to cross-repository dependency graph.',
        keyHint: 'Alt+4',
        run: () => this.app.nav.navigateTo('dependencies'),
      },
      {
        id: 'cmd-open-about',
        title: 'Open About System Page',
        meta: 'View orchestration, pipeline, and inference architecture details.',
        keyHint: 'Alt+8',
        run: () => this.app.nav.navigateTo('about'),
      },
      {
        id: 'cmd-export-report',
        title: 'Export Report JSON',
        meta: 'Download current sprint result, metadata, notes, and annotations.',
        keyHint: 'Export',
        disabled: !this.state.lastResult,
        run: () => this.app.exporter.exportCurrentRun('json'),
      },
      {
        id: 'cmd-export-markdown',
        title: 'Export Report Markdown',
        meta: 'Generate a reproducible markdown report.',
        keyHint: 'MD',
        disabled: !this.state.lastResult,
        run: () => this.app.exporter.exportCurrentRun('md'),
      },
      {
        id: 'cmd-export-pdf',
        title: 'Export Report PDF',
        meta: 'Open a print-ready report for PDF export.',
        keyHint: 'PDF',
        disabled: !this.state.lastResult,
        run: () => this.app.exporter.exportCurrentRun('pdf'),
      },
      {
        id: 'cmd-copy-link',
        title: 'Copy Shared Dashboard Link',
        meta: 'Copy deep-linked page/org/run/filter state.',
        keyHint: 'Link',
        run: () => this.app.deepLink.copyDashboardDeepLink(),
      },
      {
        id: 'cmd-load-sample',
        title: 'Load Sample Sprint',
        meta: 'Load first available sprint JSON sample into editor.',
        keyHint: 'Sample',
        run: () => this.app.analysis.loadSampleShortcut(),
      },
    ];
  }

  renderCommandPaletteList() {
    const listEl = document.getElementById('command-list');
    if (!listEl) return;

    const query = this.state.commandPalette.query.trim().toLowerCase();
    const commands = this.getCommandActions().filter(cmd => {
      if (!query) return true;
      return cmd.title.toLowerCase().includes(query) || cmd.meta.toLowerCase().includes(query);
    });

    this.state.commandPalette.commands = commands;

    if (!commands.length) {
      this.state.commandPalette.selectedIndex = 0;
      listEl.innerHTML = '<div class="command-empty">No matching commands found.</div>';
      return;
    }

    this.state.commandPalette.selectedIndex = Math.max(
      0,
      Math.min(this.state.commandPalette.selectedIndex, commands.length - 1),
    );

    listEl.innerHTML = commands.map((cmd, index) => {
      const isActive = index === this.state.commandPalette.selectedIndex;
      const disabledClass = cmd.disabled ? 'disabled' : '';
      return `<div class="command-item ${isActive ? 'active' : ''} ${disabledClass}" onclick="executeCommandFromPalette(${index})">
      <div>
        <div class="command-title">${escapeHtml(cmd.title)}</div>
        <div class="command-meta">${escapeHtml(cmd.meta)}</div>
      </div>
      <div class="command-key">${escapeHtml(cmd.keyHint || '')}</div>
    </div>`;
    }).join('');
  }

  openCommandPalette() {
    const palette = document.getElementById('command-palette');
    const backdrop = document.getElementById('command-backdrop');
    const search = document.getElementById('command-search');
    if (!palette || !backdrop || !search) return;

    this.state.commandPalette.open = true;
    this.state.commandPalette.query = '';
    this.state.commandPalette.selectedIndex = 0;

    palette.classList.add('open');
    palette.setAttribute('aria-hidden', 'false');
    backdrop.classList.add('open');
    search.value = '';
    this.renderCommandPaletteList();

    setTimeout(() => search.focus(), 20);
  }

  closeCommandPalette() {
    const palette = document.getElementById('command-palette');
    const backdrop = document.getElementById('command-backdrop');
    if (!palette || !backdrop) return;

    this.state.commandPalette.open = false;
    this.state.commandPalette.commands = [];
    palette.classList.remove('open');
    palette.setAttribute('aria-hidden', 'true');
    backdrop.classList.remove('open');
  }

  onCommandSearchInput(value) {
    this.state.commandPalette.query = value || '';
    this.state.commandPalette.selectedIndex = 0;
    this.renderCommandPaletteList();
  }

  executeCommandFromPalette(index) {
    const cmd = this.state.commandPalette.commands[index];
    if (!cmd) return;
    if (cmd.disabled) {
      showToast('This command is currently unavailable', 'info');
      return;
    }

    this.closeCommandPalette();
    setTimeout(() => cmd.run(), 0);
  }

  onCommandSearchKeydown(event) {
    if (!this.state.commandPalette.open) return;

    if (event.key === 'ArrowDown') {
      event.preventDefault();
      this.state.commandPalette.selectedIndex = Math.min(
        this.state.commandPalette.selectedIndex + 1,
        Math.max(this.state.commandPalette.commands.length - 1, 0),
      );
      this.renderCommandPaletteList();
      return;
    }

    if (event.key === 'ArrowUp') {
      event.preventDefault();
      this.state.commandPalette.selectedIndex = Math.max(this.state.commandPalette.selectedIndex - 1, 0);
      this.renderCommandPaletteList();
      return;
    }

    if (event.key === 'Enter') {
      event.preventDefault();
      this.executeCommandFromPalette(this.state.commandPalette.selectedIndex);
      return;
    }

    if (event.key === 'Escape') {
      event.preventDefault();
      this.closeCommandPalette();
    }
  }
}

/** Global keyboard shortcuts and card-to-card focus navigation. */
class KeyboardController extends AppComponent {
  bindSidebarKeyboardNavigation() {
    document.querySelectorAll('.nav-item').forEach(item => {
      item.setAttribute('tabindex', '0');
      item.setAttribute('role', 'button');
      item.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          item.click();
        }
      });
    });
  }

  getActivePageCards() {
    const page = document.querySelector('.page-view.active');
    if (!page) return [];

    return Array.from(page.querySelectorAll('.card, .stat-card, .item-card, .metric-tile, .compare-card'));
  }

  refreshFocusableCards() {
    const cards = this.getActivePageCards();
    cards.forEach(card => {
      card.classList.add('focusable-card');
      card.setAttribute('tabindex', '-1');
    });

    if (!cards.length) {
      this.state.keyboard.cardFocusIndex = -1;
      return;
    }

    this.state.keyboard.cardFocusIndex = Math.min(
      Math.max(this.state.keyboard.cardFocusIndex, 0),
      cards.length - 1,
    );
  }

  focusAdjacentCard(step) {
    const cards = this.getActivePageCards();
    if (!cards.length) {
      showToast('No focusable cards on this page', 'info');
      return;
    }

    if (this.state.keyboard.cardFocusIndex < 0) {
      this.state.keyboard.cardFocusIndex = step > 0 ? 0 : cards.length - 1;
    } else {
      this.state.keyboard.cardFocusIndex = (this.state.keyboard.cardFocusIndex + step + cards.length) % cards.length;
    }

    cards.forEach(card => card.setAttribute('tabindex', '-1'));
    const targetCard = cards[this.state.keyboard.cardFocusIndex];
    targetCard.setAttribute('tabindex', '0');
    targetCard.focus();
    targetCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }

  activateFocusedCardAction() {
    const cards = this.getActivePageCards();
    if (!cards.length || this.state.keyboard.cardFocusIndex < 0) return;

    const card = cards[this.state.keyboard.cardFocusIndex];
    const action = card.querySelector('button, a, [onclick]');
    if (action && typeof action.click === 'function') {
      action.click();
    } else {
      showToast('No direct action found on focused card', 'info');
    }
  }

  handleGlobalKeyboardShortcuts(event) {
    const key = (event.key || '').toLowerCase();
    const comboCmdK = (event.metaKey || event.ctrlKey) && key === 'k';

    if (comboCmdK) {
      event.preventDefault();
      if (this.state.commandPalette.open) {
        this.app.palette.closeCommandPalette();
      } else {
        this.app.palette.openCommandPalette();
      }
      return;
    }

    if (event.key === 'Escape') {
      if (this.state.commandPalette.open) {
        this.app.palette.closeCommandPalette();
        return;
      }

      this.app.drawer.closeExplainabilityDrawer();
      return;
    }

    if (this.state.commandPalette.open || isTypingTarget(event.target)) {
      return;
    }

    if (event.altKey && ['1', '2', '3', '4', '5', '6', '7', '8'].includes(event.key)) {
      event.preventDefault();
      const pageMap = {
        '1': 'dashboard',
        '2': 'analyze',
        '3': 'results',
        '4': 'dependencies',
        '5': 'recommendations',
        '6': 'ingestion',
        '7': 'settings',
        '8': 'about',
      };
      const page = pageMap[event.key];
      this.app.nav.navigateTo(page);
      if (page === 'dashboard') {
        this.app.dashboard.renderDashboard();
      }
      return;
    }

    if (event.altKey && event.key === '.') {
      event.preventDefault();
      this.focusAdjacentCard(1);
      return;
    }

    if (event.altKey && event.key === ',') {
      event.preventDefault();
      this.focusAdjacentCard(-1);
      return;
    }

    if (event.altKey && event.key === 'Enter') {
      event.preventDefault();
      this.activateFocusedCardAction();
    }
  }
}
