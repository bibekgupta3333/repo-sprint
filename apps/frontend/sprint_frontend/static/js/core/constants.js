/* Static configuration shared by every component. */

const STORAGE_KEYS = {
  activeFilters: 'sprint-ui.active-filters.v1',
  filterPresets: 'sprint-ui.filter-presets.v1',
  runNotes: 'sprint-ui.run-notes.v1',
  teamAnnotations: 'sprint-ui.team-annotations.v1',
  theme: 'sprint-ui.theme.v1',
};

const DEFAULT_VIEW_FILTERS = {
  organization: '',
  dateRange: 'all',
  riskThreshold: 'all',
  sourceMode: 'all',
};

const DASHBOARD_PAGES = ['dashboard', 'analyze', 'results', 'dependencies', 'recommendations', 'ingestion', 'settings', 'about'];
const DRILLDOWN_DEFAULT_SORT = { key: 'z_delta', direction: 'desc' };
const SOURCE_RELIABILITY_SCORES = {
  llm: 1,
  fallback: 0.65,
  hybrid: 0.78,
  rule_based: 0.55,
  error: 0.2,
};

// ── Agent pipeline stages ──
const STAGES = [
  { name: 'Router',           icon: '🔀', desc: 'Validating input & preparing state…' },
  { name: 'Data Collector',   icon: '📥', desc: 'Fetching GitHub issues, PRs, commits…' },
  { name: 'Dep Graph',        icon: '🔗', desc: 'Mapping cross-repo dependencies…' },
  { name: 'Feature Eng.',     icon: '⚙️', desc: 'Extracting 18 metrics across 5 categories…' },
  { name: 'Synthetic Gen.',   icon: '🧬', desc: 'Generating cold-start bootstrapping data…' },
  { name: 'Embedding RAG',    icon: '🧲', desc: 'Building RAG context via ChromaDB…' },
  { name: 'LLM Reasoner',     icon: '🤖', desc: 'Predicting completion probability via Ollama…' },
  { name: 'Sprint Analyzer',  icon: '📈', desc: 'Computing composite health score…' },
  { name: 'LoRA Training',    icon: '🎓', desc: 'Continuous learning — adapter check…' },
  { name: 'Risk Assessor',    icon: '🛡️', desc: 'Identifying blockers & velocity gaps…' },
  { name: 'Recommender',      icon: '💡', desc: 'Generating interventions from precedent…' },
  { name: 'Explainer',        icon: '📝', desc: 'Writing evidence-backed narrative report…' },
];

const EXAMPLE_SPRINT_INPUT = {
  sprint_id: 'example_sprint_001',
  repo: 'Mintplex-Labs/anything-llm',
  start_date: '2026-03-01T00:00:00Z',
  end_date: '2026-03-14T23:59:59Z',
  issues: [
    {
      number: 101,
      title: 'Stabilize authentication refresh flow',
      body: 'Intermittent session drops under concurrent API calls. Must complete before release candidate.',
      state: 'closed',
      labels: ['backend', 'auth', 'priority-high'],
      created_at: '2026-03-01T09:12:00Z',
      updated_at: '2026-03-03T11:45:00Z',
      closed_at: '2026-03-03T11:45:00Z',
      author: 'alice',
      url: 'https://github.com/Mintplex-Labs/anything-llm/issues/101',
      related_prs: [201],
    },
    {
      number: 102,
      title: 'Improve vector search latency for dashboard query mode',
      body: 'Search endpoint exceeds P95 target in peak ingestion windows.',
      state: 'open',
      labels: ['performance', 'rag', 'priority-medium'],
      created_at: '2026-03-02T10:05:00Z',
      updated_at: '2026-03-10T14:20:00Z',
      author: 'bob',
      url: 'https://github.com/Mintplex-Labs/anything-llm/issues/102',
      related_prs: [202],
    },
    {
      number: 103,
      title: 'Add explainability panel evidence grouping',
      body: 'Group citations by issue/PR/commit so non-technical stakeholders can review faster.',
      state: 'open',
      labels: ['frontend', 'ux', 'explainability'],
      created_at: '2026-03-04T13:30:00Z',
      updated_at: '2026-03-11T08:55:00Z',
      author: 'carol',
      url: 'https://github.com/Mintplex-Labs/anything-llm/issues/103',
      related_prs: [203],
    },
  ],
  pull_requests: [
    {
      number: 201,
      title: 'Fix token refresh race condition',
      body: 'Adds lock-based refresh guard and retries for transient auth provider errors.',
      state: 'closed',
      labels: ['auth', 'bugfix'],
      author: 'alice',
      additions: 128,
      deletions: 36,
      commits: 4,
      created_at: '2026-03-02T07:40:00Z',
      updated_at: '2026-03-03T11:40:00Z',
      closed_at: '2026-03-03T11:40:00Z',
      merged_at: '2026-03-03T11:40:00Z',
      url: 'https://github.com/Mintplex-Labs/anything-llm/pull/201',
      file_diffs: [
        { filename: 'src/auth/session.ts', status: 'modified', additions: 74, deletions: 19 },
        { filename: 'src/auth/token.ts', status: 'modified', additions: 54, deletions: 17 },
      ],
    },
    {
      number: 202,
      title: 'Optimize retrieval query batching',
      body: 'Introduces request coalescing and adaptive chunk sizes for lower latency.',
      state: 'open',
      labels: ['performance', 'rag'],
      author: 'david',
      additions: 212,
      deletions: 61,
      commits: 6,
      created_at: '2026-03-05T08:25:00Z',
      updated_at: '2026-03-12T16:50:00Z',
      url: 'https://github.com/Mintplex-Labs/anything-llm/pull/202',
      file_diffs: [
        { filename: 'src/retrieval/query_runner.py', status: 'modified', additions: 147, deletions: 44 },
        { filename: 'src/retrieval/cache.py', status: 'modified', additions: 65, deletions: 17 },
      ],
    },
  ],
  commits: [
    {
      sha: 'a1b2c3d',
      sha_full: 'a1b2c3d4e5f67890aabbccddeeff001122334455',
      message: 'fix(auth): guard refresh flow under concurrent load',
      body: 'Prevents duplicate refresh calls and session invalidation race.',
      author: 'alice',
      created_at: '2026-03-03T11:10:00Z',
      url: 'https://github.com/Mintplex-Labs/anything-llm/commit/a1b2c3d4e5f67890aabbccddeeff001122334455',
      diff: {
        total_additions: 45,
        total_deletions: 12,
        files_changed: 3,
        file_diffs: [
          { filename: 'src/auth/session.ts', status: 'modified', additions: 22, deletions: 5 },
          { filename: 'src/auth/token.ts', status: 'modified', additions: 17, deletions: 4 },
          { filename: 'tests/auth/session.test.ts', status: 'modified', additions: 6, deletions: 3 },
        ],
      },
    },
    {
      sha: 'd4e5f6a',
      sha_full: 'd4e5f6a7b8c90123ddeeffaabb11223344556677',
      message: 'perf(rag): coalesce vector queries for dashboard latency',
      body: 'Bundles near-simultaneous requests and improves chunk planning.',
      author: 'david',
      created_at: '2026-03-10T15:42:00Z',
      url: 'https://github.com/Mintplex-Labs/anything-llm/commit/d4e5f6a7b8c90123ddeeffaabb11223344556677',
      diff: {
        total_additions: 62,
        total_deletions: 18,
        files_changed: 4,
        file_diffs: [
          { filename: 'src/retrieval/query_runner.py', status: 'modified', additions: 35, deletions: 10 },
          { filename: 'src/retrieval/batching.py', status: 'modified', additions: 18, deletions: 5 },
          { filename: 'src/retrieval/cache.py', status: 'modified', additions: 7, deletions: 2 },
          { filename: 'tests/retrieval/query_runner.test.py', status: 'modified', additions: 2, deletions: 1 },
        ],
      },
    },
  ],
};
