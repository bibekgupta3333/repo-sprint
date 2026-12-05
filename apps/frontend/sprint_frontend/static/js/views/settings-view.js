/* Settings tab: health check, model selection, preferences. */

/** Settings tab: backend health indicator, model selector and preferences. */
class SettingsView extends AppComponent {
  async checkHealth() {
    try {
      const resp = await this.api.getHealth();
      const data = await resp.json();
      const dot = document.getElementById('health-dot');
      const text = document.getElementById('health-text');
      if (data.orchestrator_ready) {
        dot.style.background = 'var(--emerald)';
        text.textContent = 'System Ready';
      } else {
        dot.style.background = 'var(--amber)';
        text.textContent = 'Orchestrator Unavailable';
      }
    } catch (_) {
      const dot = document.getElementById('health-dot');
      const text = document.getElementById('health-text');
      dot.style.background = 'var(--rose)';
      text.textContent = 'Disconnected';
    }
  }

  async loadAvailableModels() {
    try {
      console.log('Fetching available models from /api/models...');
      const resp = await this.api.listModels();
      console.log('API response status:', resp.status);
      const data = await resp.json();
      console.log('API response data:', data);

      if (data.status === 'ok' && data.models) {
        console.log('Successfully loaded', data.models.length, 'models');
        this.state.models.available = data.models;
        this.state.models.current = data.current_model;
        this.state.models.selected = this.state.models.current;
        console.log('this.state.models updated:', this.state.models);
        this.populateModelSelector();
      } else {
        console.warn('Failed to load models:', data.error);
        showToast('Could not load available models', 'warning');
      }
    } catch (error) {
      console.warn('Error fetching models:', error);
      showToast('Failed to fetch available models', 'warning');
    }
  }

  populateModelSelector() {
    const selector = document.getElementById('model-selector');
    console.log('populateModelSelector called. Selector element:', selector);
    if (!selector) {
      console.warn('Model selector element not found in DOM');
      return;
    }

    selector.innerHTML = '';

    if (this.state.models.available.length === 0) {
      console.warn('No models available to populate');
      const option = document.createElement('option');
      option.value = '';
      option.textContent = 'No models available';
      option.disabled = true;
      selector.appendChild(option);
      return;
    }

    console.log('Populating selector with', this.state.models.available.length, 'models');
    this.state.models.available.forEach(model => {
      const option = document.createElement('option');
      option.value = model.name;

      // Format model display name
      let displayName = model.name;
      if (model.name === this.state.models.current) {
        displayName += ' (default)';
      }
      option.textContent = displayName;

      // Select the current model by default
      if (model.name === this.state.models.current) {
        option.selected = true;
      }

      selector.appendChild(option);
    });

    console.log('Model selector populated with', selector.options.length - 1, 'options');

    // Bind the change listener once; this method runs on every model refresh.
    if (!selector.dataset.changeBound) {
      selector.addEventListener('change', (e) => {
        this.state.models.selected = e.target.value || this.state.models.current;
        console.log('Model selected changed to:', this.state.models.selected);
      });
      selector.dataset.changeBound = 'true';
    }
  }

  toggleAutoRefresh(checked) {
    this.state.settings.autoRefresh = checked;
    if (checked) {
      showToast('Auto-refresh enabled (30s)', 'info');
    }
  }
}
