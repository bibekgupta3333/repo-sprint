/* HTTP access to the FastAPI backend. */

/**
 * Owns every `fetch` call. Methods return the raw `Response` promise so that
 * callers keep their existing `resp.ok` / `resp.json()` handling unchanged.
 */
class ApiClient {
  listOrganizations() {
    return fetch('/api/results/orgs');
  }

  getOrganizationHistory(orgName) {
    return fetch(`/api/results/org/${encodeURIComponent(orgName)}/history?limit=40`);
  }

  getOrganizationResult(orgName, runId = '') {
    const runIdQuery = runId ? `?run_id=${encodeURIComponent(runId)}` : '';
    return fetch(`/api/results/org/${encodeURIComponent(orgName)}${runIdQuery}`);
  }

  listSprintFiles() {
    return fetch('/api/data/sprints');
  }

  getSprintFile(filename) {
    return fetch(`/api/data/sprint/${encodeURIComponent(filename)}`);
  }

  /** POST an analysis request; `url` is one of the ANALYZE_* endpoints below. */
  analyze(url, payload) {
    return this.postJson(url, payload);
  }

  getHealth() {
    return fetch('/api/health');
  }

  listModels() {
    return fetch('/api/models');
  }

  startOrgPipeline(payload) {
    return this.postJson('/api/ingestion/org-pipeline/start', payload);
  }

  getOrgPipelineStatus(jobId) {
    return fetch(`/api/ingestion/org-pipeline/${encodeURIComponent(jobId)}`);
  }

  postJson(url, payload) {
    return fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
  }
}

ApiClient.ANALYZE_MOCK = '/api/analyze/mock';
ApiClient.ANALYZE_QUERY = '/api/analyze/query';
ApiClient.ANALYZE_SPRINT = '/api/analyze/sprint';
ApiClient.ANALYZE_REPOS = '/api/analyze';
