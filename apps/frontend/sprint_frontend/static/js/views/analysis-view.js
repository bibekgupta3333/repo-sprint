/* Sprint Analysis tab: input editor, sample files and pipeline run. */

/** Controller for the Sprint Analysis tab, including the animated agent pipeline. */
class AnalysisView extends AppComponent {
  constructor(app) {
    super(app);
    this.animTimer = null;
    this.stageIdx = 0;
  }

  setInputMode(mode) {
    this.state.inputMode = mode === 'query' ? 'query' : 'json';

    const jsonTab = document.getElementById('tab-input-json');
    const queryTab = document.getElementById('tab-input-query');
    const jsonPane = document.getElementById('json-input-pane');
    const queryPane = document.getElementById('query-input-pane');
    const modeLabel = document.getElementById('input-mode-label');

    if (jsonTab && queryTab) {
      jsonTab.classList.toggle('active', this.state.inputMode === 'json');
      queryTab.classList.toggle('active', this.state.inputMode === 'query');
    }

    if (jsonPane && queryPane) {
      jsonPane.classList.toggle('input-pane-hidden', this.state.inputMode !== 'json');
      queryPane.classList.toggle('input-pane-hidden', this.state.inputMode !== 'query');
    }

    if (modeLabel) {
      modeLabel.textContent = this.state.inputMode === 'json' ? 'JSON Input' : 'Query Text';
    }

    this.app.deepLink.syncDeepLinkState();
  }

  async loadSampleShortcut() {
    this.app.nav.navigateTo('analyze');
    if (!this.state.sprintFiles.length) {
      await this.loadSprintFiles();
    }

    if (!this.state.sprintFiles.length) {
      this.loadExampleSprintInput();
      showToast('Dataset sample unavailable — loaded built-in example sprint', 'info');
      return;
    }

    await this.loadSprintFile(this.state.sprintFiles[0]);
  }

  startNewRunShortcut() {
    this.app.nav.navigateTo('analyze');
    const runBtn = document.getElementById('btn-run');
    const sprintInput = document.getElementById('sprint-json');
    if (runBtn) runBtn.scrollIntoView({ behavior: 'smooth', block: 'center' });
    if (sprintInput) sprintInput.focus();
  }

  async loadSprintFiles() {
    try {
      const resp = await this.api.listSprintFiles();
      if (!resp.ok) return;
      const data = await resp.json();
      this.state.sprintFiles = data.files || [];
      this.renderFileChips();
    } catch (_) { /* ignore */ }
  }

  renderFileChips() {
    const container = document.getElementById('file-chips');
    if (!container) return;
    container.innerHTML = this.state.sprintFiles.map(f =>
      `<div class="file-chip" onclick="loadSprintFile('${f}', this)" title="Load ${f}">${f.replace('data/', '').replace('.json', '')}</div>`
    ).join('');
  }

  async loadSprintFile(filename, chipElement) {
    try {
      const resp = await this.api.getSprintFile(filename);
      if (!resp.ok) throw new Error('Failed to load');
      const data = await resp.json();

      // Auto-fill owner/repo from first sprint
      const sprint = Array.isArray(data) ? data[0] : data;
      if (sprint && sprint.repo) {
        const parts = sprint.repo.split('/');
        if (parts.length === 2) {
          document.getElementById('owner-input').value = parts[0];
          document.getElementById('repo-input').value = parts[1];
        }
      }

      // Put JSON into editor (first sprint only for readability, or full array)
      const jsonStr = JSON.stringify(Array.isArray(data) ? data[0] : data, null, 2);
      document.getElementById('sprint-json').value = jsonStr;

      // Mark active chip
      document.querySelectorAll('.file-chip').forEach(el => el.classList.remove('active'));
      if (chipElement) {
        chipElement.classList.add('active');
      }
      showToast(`Loaded: ${filename}`, 'success');
    } catch (err) {
      showToast(`Failed to load: ${err.message}`, 'error');
    }
  }

  handleFileUpload(input) {
    const file = input.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      document.getElementById('sprint-json').value = e.target.result;
      showToast(`Uploaded: ${file.name}`, 'success');

      // Try to parse and auto-fill owner/repo
      try {
        const data = JSON.parse(e.target.result);
        const sprint = Array.isArray(data) ? data[0] : data;
        if (sprint && sprint.repo) {
          const parts = sprint.repo.split('/');
          if (parts.length === 2) {
            document.getElementById('owner-input').value = parts[0];
            document.getElementById('repo-input').value = parts[1];
          }
        }
      } catch (_) { /* ignore parse errors */ }
    };
    reader.readAsText(file);
  }

  formatJson() {
    const textarea = document.getElementById('sprint-json');
    try {
      const parsed = JSON.parse(textarea.value);
      textarea.value = JSON.stringify(parsed, null, 2);
      showToast('JSON formatted', 'success');
    } catch (e) {
      showToast('Invalid JSON: ' + e.message, 'error');
    }
  }

  clearJson() {
    document.getElementById('sprint-json').value = '';
    document.querySelectorAll('.file-chip').forEach(el => el.classList.remove('active'));
  }

  loadExampleSprintInput() {
    this.setInputMode('json');

    const sprintInput = document.getElementById('sprint-json');
    const ownerInput = document.getElementById('owner-input');
    const repoInput = document.getElementById('repo-input');

    if (sprintInput) {
      sprintInput.value = JSON.stringify(EXAMPLE_SPRINT_INPUT, null, 2);
      sprintInput.focus();
    }

    if (ownerInput && repoInput) {
      const [owner, repo] = EXAMPLE_SPRINT_INPUT.repo.split('/');
      ownerInput.value = owner || '';
      repoInput.value = repo || '';
    }

    document.querySelectorAll('.file-chip').forEach(el => el.classList.remove('active'));
    showToast('Loaded built-in example sprint input', 'success');
  }

  resetPipeline() {
    document.querySelectorAll('.agent-node').forEach(n => {
      n.classList.remove('active', 'done', 'error');
    });
  }

  advancePipeline(idx) {
    const nodes = document.querySelectorAll('.agent-node');
    nodes.forEach((n, i) => {
      if (i < idx) { n.classList.add('done'); n.classList.remove('active'); }
      else if (i === idx) { n.classList.add('active'); n.classList.remove('done'); }
      else { n.classList.remove('active', 'done'); }
    });
  }

  async runAnalysis(mode) {
    if (this.state.isRunning) return;
    this.state.isRunning = true;

    const btnRun = document.getElementById('btn-run');
    const btnMock = document.getElementById('btn-mock');
    const statusBar = document.getElementById('status-bar');
    const statusText = document.getElementById('status-text');
    const consoleLogs = document.getElementById('console-logs');
    const errorBanner = document.getElementById('error-banner');
    const resultsArea = document.getElementById('results-area');

    btnRun.disabled = btnMock.disabled = true;
    errorBanner.classList.remove('visible');
    resultsArea.classList.remove('visible');
    consoleLogs.innerHTML = '';
    consoleLogs.classList.add('visible');
    statusBar.classList.add('visible');
    this.resetPipeline();
    this.stageIdx = 0;

    // Pipeline animation
    this.animTimer = setInterval(() => {
      if (this.stageIdx < STAGES.length) {
        this.advancePipeline(this.stageIdx);
        statusText.textContent = `[${this.stageIdx + 1}/${STAGES.length}] ${STAGES[this.stageIdx].name} — ${STAGES[this.stageIdx].desc}`;
        const line = document.createElement('div');
        line.className = 'log-line';
        line.textContent = `[${new Date().toLocaleTimeString()}] Agent ${this.stageIdx + 1}: ${STAGES[this.stageIdx].name} → ${STAGES[this.stageIdx].desc}`;
        consoleLogs.appendChild(line);
        consoleLogs.scrollTop = consoleLogs.scrollHeight;
        this.stageIdx++;
      }
    }, 1600);

    // Build payload
    const owner = document.getElementById('owner-input').value.trim();
    const repo = document.getElementById('repo-input').value.trim();
    const evalMode = document.getElementById('eval-mode').value;
    const sprintJsonStr = document.getElementById('sprint-json').value.trim();
    const queryText = document.getElementById('query-input')?.value.trim() || '';

    let url, payload;

    if (mode === 'mock') {
      url = ApiClient.ANALYZE_MOCK;
      payload = { eval_mode: evalMode };
    } else if (this.state.inputMode === 'query') {
      if (!owner || !repo) {
        clearInterval(this.animTimer);
        statusText.textContent = '❌ Missing repository context';
        document.getElementById('error-text').textContent = 'Please provide both owner and repository for query input mode.';
        errorBanner.classList.add('visible');
        btnRun.disabled = btnMock.disabled = false;
        this.state.isRunning = false;
        return;
      }

      if (!queryText) {
        clearInterval(this.animTimer);
        statusText.textContent = '❌ Missing query text';
        document.getElementById('error-text').textContent = 'Please enter query input text before running inference.';
        errorBanner.classList.add('visible');
        btnRun.disabled = btnMock.disabled = false;
        this.state.isRunning = false;
        return;
      }

      url = ApiClient.ANALYZE_QUERY;
      payload = {
        owner,
        repo,
        query_text: queryText,
        eval_mode: evalMode,
        model: this.state.models.selected || undefined,
      };
    } else if (sprintJsonStr) {
      url = ApiClient.ANALYZE_SPRINT;
      let sprintData;
      try {
        sprintData = JSON.parse(sprintJsonStr);
      } catch (e) {
        clearInterval(this.animTimer);
        statusText.textContent = '❌ Invalid JSON input';
        document.getElementById('error-text').textContent = 'Sprint JSON is not valid: ' + e.message;
        errorBanner.classList.add('visible');
        btnRun.disabled = btnMock.disabled = false;
        this.state.isRunning = false;
        return;
      }
      payload = {
        owner: owner,
        repo: repo,
        sprint_data: sprintData,
        eval_mode: evalMode,
        model: this.state.models.selected || undefined,
      };
    } else {
      url = ApiClient.ANALYZE_REPOS;
      const repoStr = owner && repo ? `${owner}/${repo}` : repo || owner;
      if (!repoStr) {
        clearInterval(this.animTimer);
        statusText.textContent = '❌ Missing repository';
        document.getElementById('error-text').textContent = 'Please provide owner and repository name, or paste sprint JSON data.';
        errorBanner.classList.add('visible');
        btnRun.disabled = btnMock.disabled = false;
        this.state.isRunning = false;
        return;
      }
      payload = { repositories: [repoStr], eval_mode: evalMode, model: this.state.models.selected || undefined };
    }

    try {
      const resp = await this.api.analyze(url, payload);
      clearInterval(this.animTimer);
      const data = await resp.json();

      if (!resp.ok || data.error) {
        throw { message: data.error || 'Unknown error', traceback: data.traceback || '' };
      }

      // Finish remaining stages
      while (this.stageIdx < STAGES.length) {
        const line = document.createElement('div');
        line.className = 'log-line';
        line.textContent = `[${new Date().toLocaleTimeString()}] Agent ${this.stageIdx + 1}: ${STAGES[this.stageIdx].name} ✓`;
        consoleLogs.appendChild(line);
        this.stageIdx++;
      }
      this.advancePipeline(STAGES.length);
      document.querySelectorAll('.agent-node').forEach(n => n.classList.add('done'));
      statusText.textContent = '✅ Pipeline complete — all 11 agents finished';

      this.state.lastResult = data.result;
      this.state.selectedOrganization = data.organization || this.state.selectedOrganization;
      this.state.selectedRunId = data.run_id || '';
      this.app.deepLink.syncDeepLinkState();
      await this.app.orgs.refreshOrganizationIndex();
      if (this.state.selectedOrganization) {
        await this.app.orgs.loadOrganizationHistory(this.state.selectedOrganization);
      }

      this.app.results.renderResults(data.result);
      showToast('Analysis complete!', 'success');

      // Update nav badge
      document.querySelector('[data-page="results"]').classList.add('has-data');

    } catch (e) {
      clearInterval(this.animTimer);
      statusText.textContent = '❌ Pipeline failed';
      document.getElementById('error-text').textContent =
        (e.message || e) + (e.traceback ? '\n\n' + e.traceback : '');
      errorBanner.classList.add('visible');
      showToast('Analysis failed', 'error');
    } finally {
      btnRun.disabled = btnMock.disabled = false;
      this.state.isRunning = false;
    }
  }
}
