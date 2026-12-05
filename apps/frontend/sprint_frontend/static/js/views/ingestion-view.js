/* Ingestion tab: org pipeline job submission and polling. */

/** Ingestion tab: submits the org pipeline job and polls its status. */
class IngestionView extends AppComponent {
  onSyntheticStepChange() {
    const step = document.getElementById('ingestion-synthetic-step');
    const syntheticCount = document.getElementById('ingestion-synthetic-count');
    const syntheticPersonas = document.getElementById('ingestion-synthetic-personas');

    if (!step || !syntheticCount || !syntheticPersonas) return;

    const isGenerate = step.value === 'generate';
    syntheticCount.disabled = !isGenerate;
    syntheticPersonas.disabled = !isGenerate;
  }

  setIngestionStatus(message, tone = 'info') {
    const statusEl = document.getElementById('ingestion-status');
    if (!statusEl) return;

    statusEl.textContent = message;
    statusEl.classList.remove('success', 'error');
    if (tone === 'success' || tone === 'error') {
      statusEl.classList.add(tone);
    }
  }

  setIngestionOutput(text) {
    const outputEl = document.getElementById('ingestion-output');
    if (!outputEl) return;
    outputEl.textContent = text;
    outputEl.scrollTop = 0;
  }

  clearIngestionOutput() {
    this.setIngestionStatus('Ready. Configure organization and repos, then run.', 'info');
    this.setIngestionOutput('No ingestion run yet.');
  }

  async runOrgPipelineIngestion() {
    if (this.state.ingestion.running) return;

    const orgLinkInput = document.getElementById('ingestion-org-link');
    const reposInput = document.getElementById('ingestion-repos');
    const repoCountInput = document.getElementById('ingestion-repo-count');
    const syntheticStepInput = document.getElementById('ingestion-synthetic-step');
    const syntheticCountInput = document.getElementById('ingestion-synthetic-count');
    const syntheticPersonasInput = document.getElementById('ingestion-synthetic-personas');
    const includeForksInput = document.getElementById('ingestion-include-forks');
    const queryTestInput = document.getElementById('ingestion-enable-query-test');
    const dryRunInput = document.getElementById('ingestion-dry-run');
    const runBtn = document.getElementById('ingestion-run-btn');

    if (!orgLinkInput || !reposInput || !repoCountInput || !syntheticStepInput || !syntheticCountInput ||
        !syntheticPersonasInput || !includeForksInput || !queryTestInput || !dryRunInput || !runBtn) {
      showToast('Ingestion controls are not available on this page.', 'error');
      return;
    }

    const orgLink = orgLinkInput.value.trim();
    if (!orgLink) {
      this.setIngestionStatus('Organization URL or name is required.', 'error');
      showToast('Provide organization URL or name first.', 'error');
      return;
    }

    const repos = parseIngestionRepos(reposInput.value);
    let repoCount = Number.parseInt(repoCountInput.value || '1', 10);
    if (!Number.isFinite(repoCount) || repoCount < 1) {
      repoCount = 1;
    }
    if (repos.length > repoCount) {
      repoCount = repos.length;
      repoCountInput.value = String(repoCount);
    }

    const syntheticStep = syntheticStepInput.value;
    let syntheticCount = Number.parseInt(syntheticCountInput.value || '100', 10);
    if (!Number.isFinite(syntheticCount) || syntheticCount < 1) {
      syntheticCount = 100;
    }

    const payload = {
      org_link: orgLink,
      repos,
      repo_count: repoCount,
      include_forks: includeForksInput.checked,
      synthetic_step: syntheticStep,
      synthetic_count: syntheticCount,
      synthetic_personas: syntheticPersonasInput.value,
      no_query_test: !queryTestInput.checked,
      dry_run: dryRunInput.checked,
    };

    this.state.ingestion.running = true;
    const originalLabel = runBtn.textContent;
    runBtn.disabled = true;
    runBtn.textContent = 'Running...';

    this.setIngestionStatus('Running org pipeline. This can take a few minutes...', 'info');
    this.setIngestionOutput('Submitting request...');

    try {
      const response = await this.api.startOrgPipeline(payload);

      const data = await response.json();

      if (!response.ok) {
        const message = data.error || 'Org pipeline request failed.';
        this.setIngestionStatus(message, 'error');
        this.setIngestionOutput(message);
        showToast(message, 'error');
        return;
      }

      const jobId = data.job_id;
      if (!jobId) {
        const message = 'Org pipeline did not return a job id.';
        this.setIngestionStatus(message, 'error');
        this.setIngestionOutput(message);
        showToast(message, 'error');
        return;
      }

      let finalData = null;

      while (this.state.ingestion.running) {
        await new Promise(resolve => setTimeout(resolve, 2000));

        const statusResponse = await this.api.getOrgPipelineStatus(jobId);
        const statusData = await statusResponse.json();

        if (!statusResponse.ok) {
          const message = statusData.error || 'Failed to fetch org pipeline status.';
          this.setIngestionStatus(message, 'error');
          this.setIngestionOutput(message);
          showToast(message, 'error');
          return;
        }

        const lines = [];
        lines.push(`Job ID: ${statusData.job_id || jobId}`);
        lines.push(`$ ${statusData.command || 'npm run org:pipeline -- ...'}`);
        lines.push('');
        lines.push(`Status: ${statusData.status || 'unknown'}`);

        const durationSeconds = Number(statusData.duration_seconds);
        if (Number.isFinite(durationSeconds)) {
          lines.push(`Duration: ${durationSeconds.toFixed(3)}s`);
        }
        if (statusData.returncode !== undefined && statusData.returncode !== null) {
          lines.push(`Return Code: ${statusData.returncode}`);
        }
        if (statusData.stdout_truncated) {
          lines.push('Note: stdout truncated to latest logs.');
        }
        if (statusData.stderr_truncated) {
          lines.push('Note: stderr truncated to latest logs.');
        }
        lines.push('');
        lines.push('[STDOUT]');
        lines.push(
          statusData.stdout ||
          (statusData.status === 'queued' || statusData.status === 'running'
            ? '(pipeline running; logs will be shown after completion)'
            : '(no stdout)')
        );
        lines.push('');
        lines.push('[STDERR]');
        lines.push(statusData.stderr || '(no stderr)');
        this.setIngestionOutput(lines.join('\n'));

        if (statusData.status === 'queued') {
          this.setIngestionStatus('Org pipeline is queued...', 'info');
          continue;
        }

        if (statusData.status === 'running') {
          this.setIngestionStatus('Org pipeline is running. Full history ingestion can take several minutes.', 'info');
          continue;
        }

        finalData = statusData;
        break;
      }

      if (!finalData) {
        return;
      }

      if (finalData.status === 'success') {
        this.setIngestionStatus('Org pipeline completed successfully.', 'success');
        showToast('Org pipeline completed successfully.', 'success');
        await this.app.analysis.loadSprintFiles();
      } else if (finalData.status === 'timeout') {
        const timeoutMessage = finalData.error || 'Org pipeline timed out.';
        this.setIngestionStatus(timeoutMessage, 'error');
        showToast(timeoutMessage, 'error');
      } else {
        this.setIngestionStatus('Org pipeline finished with errors. Review logs below.', 'error');
        showToast('Org pipeline finished with errors.', 'error');
      }
    } catch (error) {
      const message = `Org pipeline request failed: ${error.message}`;
      this.setIngestionStatus(message, 'error');
      this.setIngestionOutput(message);
      showToast(message, 'error');
    } finally {
      this.state.ingestion.running = false;
      runBtn.disabled = false;
      runBtn.textContent = originalLabel;
    }
  }
}
