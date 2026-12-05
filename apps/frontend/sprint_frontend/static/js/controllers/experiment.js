/* Experiment notes, team annotations and report export. */

/** Per-run experiment tags/notes and team annotations (persisted in localStorage). */
class ExperimentLog extends AppComponent {
  getExperimentRecordForCurrentRun() {
    return this.state.runNotes[this.app.orgs.getRunStorageKey()] || { tags: [], note: '', updatedAt: '' };
  }

  getTeamAnnotationsForCurrentRun() {
    const rows = this.state.teamAnnotations[this.app.orgs.getRunStorageKey()];
    return Array.isArray(rows) ? rows : [];
  }

  saveExperimentNotes() {
    if (!this.state.lastResult) {
      showToast('Load a run before adding experiment notes', 'info');
      return;
    }

    const tagsInput = document.getElementById('experiment-tags-input');
    const noteInput = document.getElementById('experiment-note-input');
    const rawTags = (tagsInput?.value || '').split(',');
    const tags = normalizeTagList(rawTags);
    const note = (noteInput?.value || '').trim();
    const storageKey = this.app.orgs.getRunStorageKey();

    this.state.runNotes[storageKey] = {
      tags,
      note,
      updatedAt: new Date().toISOString(),
    };

    this.state.persistRunNotes();
    this.app.dashboard.renderDashboard();
    showToast('Saved experiment tags and notes', 'success');
  }

  saveTeamAnnotation() {
    if (!this.state.lastResult) {
      showToast('Load a run before adding annotations', 'info');
      return;
    }

    const type = document.getElementById('annotation-type')?.value || 'general';
    const target = document.getElementById('annotation-target')?.value || 'general';
    const decision = document.getElementById('annotation-decision')?.value || 'monitor';
    const author = (document.getElementById('annotation-author')?.value || '').trim();
    const comment = (document.getElementById('annotation-comment')?.value || '').trim();

    if (!comment) {
      showToast('Add a comment before saving annotation', 'info');
      return;
    }

    const key = this.app.orgs.getRunStorageKey();
    const rows = Array.isArray(this.state.teamAnnotations[key]) ? this.state.teamAnnotations[key] : [];
    rows.unshift({
      id: `ann-${Date.now()}-${stableHash(comment).slice(0, 6)}`,
      type,
      target,
      decision,
      author: author || 'analyst',
      comment,
      createdAt: new Date().toISOString(),
    });

    this.state.teamAnnotations[key] = rows.slice(0, 120);
    this.state.persistTeamAnnotations();

    const commentInput = document.getElementById('annotation-comment');
    if (commentInput) commentInput.value = '';
    this.app.dashboard.renderDashboard();
    showToast('Annotation saved to decision log', 'success');
  }

  deleteTeamAnnotation(annotationId) {
    const key = this.app.orgs.getRunStorageKey();
    const rows = Array.isArray(this.state.teamAnnotations[key]) ? this.state.teamAnnotations[key] : [];
    const nextRows = rows.filter(item => item.id !== annotationId);
    this.state.teamAnnotations[key] = nextRows;
    this.state.persistTeamAnnotations();
    this.app.dashboard.renderDashboard();
    showToast('Annotation removed', 'info');
  }
}

/** Builds reproducibility metadata and exports the current run as JSON, Markdown or PDF. */
class ExportService extends AppComponent {
  buildReproducibilityMetadata() {
    const runMeta = this.app.orgs.getCurrentRunMeta() || {};
    const result = this.state.lastResult || {};
    const runMetrics = result.run_metrics || {};
    const evalMode = document.getElementById('eval-mode')?.value || this.state.settings.evalMode || 'resilient';
    const repositories = Array.isArray(runMeta.repositories) ? runMeta.repositories : [];

    const metadata = {
      generated_at: new Date().toISOString(),
      organization: this.state.selectedOrganization || null,
      run_id: this.state.selectedRunId || runMeta.run_id || null,
      run_created_at: runMeta.created_at || null,
      input_mode: this.state.inputMode,
      eval_mode: evalMode,
      source: runMeta.source || 'analyze',
      repositories,
      llm_backend: 'Ollama (Local)',
      vector_store: 'ChromaDB',
      analysis_source: result.analysis_source || runMetrics.source_breakdown?.analysis || null,
      risk_source: result.risk_source || runMetrics.source_breakdown?.risk || null,
      recommendation_source: result.recommendation_source || runMetrics.source_breakdown?.recommendation || null,
      app_version: '1.0.0-research-preview',
      state_url: this.app.deepLink.buildShareableDashboardUrl(),
    };

    metadata.reproducibility_fingerprint = `rep-${stableHash(JSON.stringify([
      metadata.organization,
      metadata.run_id,
      metadata.eval_mode,
      metadata.source,
      metadata.repositories.join(','),
      metadata.analysis_source,
      metadata.risk_source,
      metadata.recommendation_source,
    ]))}`;

    return metadata;
  }

  buildExportPayload() {
    const runKey = this.app.orgs.getRunStorageKey();
    return {
      metadata: this.buildReproducibilityMetadata(),
      filters: { ...this.state.filters },
      comparison_selection: [...this.state.comparisonSelection],
      experiment: this.state.runNotes[runKey] || { tags: [], note: '', updatedAt: '' },
      annotations: this.app.experiment.getTeamAnnotationsForCurrentRun(),
      result: this.state.lastResult,
    };
  }

  openPrintablePdf(markdown, metadata) {
    const printWindow = window.open('', '_blank', 'noopener,noreferrer,width=920,height=680');
    if (!printWindow) {
      showToast('Popup blocked. Allow popups to export PDF.', 'error');
      return;
    }

    const heading = `Sprint Intelligence Export - ${metadata.organization || 'organization'}`;
    const style = `
    <style>
      body { font-family: Arial, sans-serif; margin: 24px; color: #0f172a; }
      h1 { font-size: 20px; margin-bottom: 8px; }
      .meta { color: #334155; font-size: 12px; margin-bottom: 16px; }
      pre { white-space: pre-wrap; word-break: break-word; font-size: 12px; line-height: 1.55; }
    </style>
  `;

    const html = `
    <html>
      <head><title>${escapeHtml(heading)}</title>${style}</head>
      <body>
        <h1>${escapeHtml(heading)}</h1>
        <div class="meta">Run ID: ${escapeHtml(metadata.run_id || 'n/a')} · Fingerprint: ${escapeHtml(metadata.reproducibility_fingerprint || '')}</div>
        <pre>${escapeHtml(markdown)}</pre>
      </body>
    </html>
  `;

    printWindow.document.open();
    printWindow.document.write(html);
    printWindow.document.close();
    setTimeout(() => {
      printWindow.focus();
      printWindow.print();
    }, 120);
  }

  exportCurrentRun(format = 'json') {
    if (!this.state.lastResult) {
      showToast('No result available to export', 'info');
      return;
    }

    const payload = this.buildExportPayload();
    const stamp = new Date().toISOString().replace(/[:.]/g, '-');
    const org = payload.metadata.organization || 'org';
    const runId = payload.metadata.run_id || 'latest';
    const baseName = `${org}_${runId}_${stamp}`.replace(/[^A-Za-z0-9._-]+/g, '_');

    if (format === 'json') {
      downloadBlob(`sprint_export_${baseName}.json`, JSON.stringify(payload, null, 2), 'application/json');
      showToast('Exported report JSON', 'success');
      return;
    }

    const markdown = buildMarkdownExport(payload);
    if (format === 'md') {
      downloadBlob(`sprint_export_${baseName}.md`, markdown, 'text/markdown');
      showToast('Exported report Markdown', 'success');
      return;
    }

    if (format === 'pdf') {
      this.openPrintablePdf(markdown, payload.metadata || {});
      showToast('PDF export opened (print dialog)', 'success');
    }
  }
}
