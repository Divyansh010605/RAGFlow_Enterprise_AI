import React, { FormEvent, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './style.css';

// ── Types ────────────────────────────────────────────────────────────────────
type Message = { role: string; content: string; agent_id?: string; citations?: Citation[]; confidence?: number };
type Citation = { source: string; document_id?: string; score: number };
type Document = { id: string; filename: string; status: string; created_at: string };
type AgentRun = { id: string; query: string; status: string; latency_ms: number; agent_id?: string; created_at: string };
type Stats = { documents: number; queries: number; active_agents: number; average_latency_ms: number; success_rate: number };

const AGENT_CHIPS = [
  { id: 'supervisor', code: 'SUP', name: 'Auto Supervisor' },
  { id: 'planner', code: 'PLN', name: 'Planner' },
  { id: 'query_analyzer', code: 'ANL', name: 'Analyzer' },
  { id: 'rag', code: 'RAG', name: 'Document RAG' },
  { id: 'sql', code: 'SQL', name: 'Sales SQL' },
  { id: 'graph', code: 'GRF', name: 'Org Graph' },
  { id: 'evidence', code: 'EVD', name: 'Evidence' },
  { id: 'critic', code: 'CRT', name: 'Critic' },
  { id: 'response', code: 'SYN', name: 'Synthesizer' },
];

const AGENT_PLACEHOLDERS: Record<string, string> = {
  supervisor: 'Ask anything — Supervisor routes across docs, SQL, and the org graph…',
  planner: 'Describe a goal to build a phased retrieval plan…',
  query_analyzer: 'Enter a query to inspect intent, complexity, and target sources…',
  rag: 'Search your uploaded PDFs, Word docs, spreadsheets, or text files…',
  sql: 'Query regional revenue, quarter performance, or top territories…',
  graph: 'Ask who manages which region or trace reporting lines…',
  evidence: 'Inspect raw chunk relevance scores and ranked passages…',
  critic: 'Audit retrieval precision and grounding coverage for a query…',
  response: 'Request a concise, cited brief from available evidence…',
};

const NAV_ITEMS = [
  { id: 'Chat', label: 'Console' },
  { id: 'Documents', label: 'Documents' },
  { id: 'Analytics', label: 'Telemetry' },
  { id: 'Settings', label: 'System' },
];

// ── API helper ───────────────────────────────────────────────────────────────
async function api(path: string, opts: RequestInit = {}, token = '') {
  const r = await fetch(path, {
    ...opts,
    headers: { ...opts.headers, ...(token ? { Authorization: `Bearer ${token}` } : {}) },
  });
  const body = await r.json().catch(() => ({ detail: `HTTP ${r.status}` }));
  if (!r.ok) {
    const err = new Error(body.detail || 'Request failed') as Error & { status: number };
    err.status = r.status;
    throw err;
  }
  return body;
}

function parseIsoDate(d?: string): Date | null {
  if (!d) return null;
  const iso = d.includes('T') ? d : d.replace(' ', 'T');
  return new Date(iso.endsWith('Z') ? iso : iso + 'Z');
}

// ── Custom geometric routing schematic SVG ───────────────────────────────────
function RoutingSchematic() {
  return (
    <svg className="schematic-svg" viewBox="0 0 360 124" fill="none" aria-hidden="true">
      <rect x="1" y="1" width="358" height="122" stroke="#3B3A35" strokeDasharray="3 3" />
      <circle cx="38" cy="62" r="14" stroke="#E08A2E" strokeWidth="1.75" />
      <circle cx="38" cy="62" r="3.5" fill="#E08A2E" />
      <path d="M52 62H112" stroke="#EAE5DB" strokeWidth="1.5" />
      <path d="M112 62L148 26H212" stroke="#979287" strokeWidth="1.25" />
      <path d="M112 62H212" stroke="#E08A2E" strokeWidth="1.5" />
      <path d="M112 62L148 98H212" stroke="#979287" strokeWidth="1.25" />
      <rect x="212" y="14" width="66" height="24" rx="2" stroke="#EAE5DB" fill="#232320" />
      <rect x="212" y="50" width="66" height="24" rx="2" stroke="#E08A2E" fill="#232320" />
      <rect x="212" y="86" width="66" height="24" rx="2" stroke="#EAE5DB" fill="#232320" />
      <text x="245" y="30" textAnchor="middle" fill="#EAE5DB" fontSize="9.5" fontFamily="JetBrains Mono, monospace">DOCS</text>
      <text x="245" y="66" textAnchor="middle" fill="#E08A2E" fontSize="9.5" fontFamily="JetBrains Mono, monospace">SQL</text>
      <text x="245" y="102" textAnchor="middle" fill="#EAE5DB" fontSize="9.5" fontFamily="JetBrains Mono, monospace">GRAPH</text>
      <path d="M278 26L312 62M278 62H312M278 98L312 62" stroke="#6A9B78" strokeWidth="1.25" />
      <rect x="312" y="48" width="32" height="28" rx="2" fill="#E08A2E" />
      <text x="328" y="66" textAnchor="middle" fill="#191917" fontSize="9.5" fontWeight="600" fontFamily="JetBrains Mono, monospace">OUT</text>
    </svg>
  );
}

// ── App ──────────────────────────────────────────────────────────────────────
function App() {
  const [token, setToken] = useState(() => localStorage.getItem('token') || '');
  const [user, setUser] = useState<{ name: string; role: string } | null>(() => {
    try {
      const saved = localStorage.getItem('user');
      return saved ? JSON.parse(saved) : null;
    } catch {
      return null;
    }
  });
  const [page, setPage] = useState('Chat');

  // Auth form state
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [name, setName] = useState('');
  const [isRegister, setIsRegister] = useState(false);

  // Chat state
  const [query, setQuery] = useState('');
  const [messages, setMessages] = useState<Message[]>([]);
  const [busy, setBusy] = useState(false);
  const [selectedAgent, setSelectedAgent] = useState('supervisor');
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  // Upload state
  const [uploading, setUploading] = useState(false);

  // Data state
  const [docs, setDocs] = useState<Document[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [agentRuns, setAgentRuns] = useState<AgentRun[]>([]);

  // Notice state
  const [notice, setNotice] = useState('');
  const [noticeError, setNoticeError] = useState(false);
  const noticeTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  function showNotice(msg: string, isError = false) {
    if (noticeTimer.current) clearTimeout(noticeTimer.current);
    setNotice(msg);
    setNoticeError(isError);
    noticeTimer.current = setTimeout(() => setNotice(''), 5000);
  }
  function dismissNotice() {
    setNotice('');
    if (noticeTimer.current) clearTimeout(noticeTimer.current);
  }

  function navigate(p: string) {
    setPage(p);
    dismissNotice();
  }

  function signOut() {
    localStorage.removeItem('token');
    localStorage.removeItem('user');
    setToken('');
    setUser(null);
    setMessages([]);
    setDocs([]);
    setStats(null);
    setAgentRuns([]);
  }

  async function load() {
    if (!token) return;
    try {
      const [d, s, ar] = await Promise.all([
        api('/api/documents', {}, token),
        api('/api/analytics/overview', {}, token),
        api('/api/agents/runs', {}, token),
      ]);
      setDocs(d);
      setStats(s);
      setAgentRuns(ar);
    } catch (e) {
      const err = e as Error & { status?: number };
      if (err.status === 401) {
        signOut();
        return;
      }
      showNotice(err.message, true);
    }
  }

  useEffect(() => {
    load();
  }, [token]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, busy]);

  // ── Auth ─────────────────────────────────────────────────────────────────
  async function auth(e: FormEvent) {
    e.preventDefault();
    try {
      const r = await api(
        isRegister ? '/api/auth/register' : '/api/auth/login',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(isRegister ? { name, email, password } : { email, password }),
        }
      );
      localStorage.setItem('token', r.access_token);
      localStorage.setItem('user', JSON.stringify(r.user));
      setToken(r.access_token);
      setUser(r.user);
      setNotice('');
      if (isRegister) {
        showNotice(`Workspace initialized for ${r.user.name} (${r.user.role}).`);
      }
    } catch (e) {
      showNotice((e as Error).message, true);
    }
  }

  // ── Chat ─────────────────────────────────────────────────────────────────
  async function ask(e: FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    const question = query;
    setQuery('');
    setMessages(x => [...x, { role: 'user', content: question }]);
    setBusy(true);
    try {
      const r = await api(
        '/api/chat',
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ query: question, agent_id: selectedAgent }),
        },
        token
      );
      setMessages(x => [
        ...x,
        {
          role: 'assistant',
          content: r.answer,
          agent_id: r.agent_id || selectedAgent,
          citations: r.citations,
          confidence: r.confidence,
        },
      ]);
      load();
    } catch (e) {
      const err = e as Error & { status?: number };
      if (err.status === 401) {
        signOut();
        return;
      }
      setMessages(x => [...x, { role: 'assistant', content: `Error: ${err.message}`, agent_id: selectedAgent }]);
    } finally {
      setBusy(false);
    }
  }

  // ── Upload ───────────────────────────────────────────────────────────────
  async function upload(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const form = e.currentTarget;
    const f = (form.elements.namedItem('file') as HTMLInputElement).files?.[0];
    if (!f) return;
    const fd = new FormData();
    fd.append('file', f);
    setUploading(true);
    try {
      const r = await api('/api/documents/upload', { method: 'POST', body: fd }, token);
      showNotice(`Indexed "${r.filename}" (${r.chunks} chunks).`);
      if (form) form.reset();
      load();
    } catch (e) {
      const err = e as Error & { status?: number };
      if (err.status === 401) {
        signOut();
        return;
      }
      showNotice(err.message, true);
    } finally {
      setUploading(false);
    }
  }

  // ── Delete doc ───────────────────────────────────────────────────────────
  async function remove(id: string) {
    try {
      await api(`/api/documents/${id}`, { method: 'DELETE' }, token);
      setDocs(x => x.filter(d => d.id !== id));
    } catch (e) {
      showNotice((e as Error).message, true);
    }
  }

  // ── Auth screen ──────────────────────────────────────────────────────────
  if (!token) {
    return (
      <main className="auth-shell">
        <div className="console-grain" aria-hidden="true" />
        <header className="auth-topbar">
          <div className="brand-lockup">
            <span className="status-led" aria-hidden="true" />
            <span className="brand-name">RAGFLOW</span>
          </div>
          <span className="mono-meta">MODEL-09 // MULTI-AGENT RETRIEVAL CONSOLE</span>
        </header>

        <section className="auth-split">
          <div className="auth-left">
            <div className="cal-badge" aria-hidden="true">
              UNIT 09 · HYBRID RAG
            </div>
            <h1>
              Ask your files.
              <br />
              <span>Verify every line.</span>
            </h1>
            <p className="auth-copy">
              Nine focused agents query your PDFs, spreadsheets, sales SQL tables, and org graph in parallel—returning cited answers, not guesses.
            </p>
            <RoutingSchematic />
            <div className="spec-strip">
              <div>
                <span>SEARCH</span>
                <strong>BM25 + Cosine</strong>
              </div>
              <div>
                <span>DATA</span>
                <strong>SQL + Neo4j</strong>
              </div>
              <div>
                <span>GUARD</span>
                <strong>Read-only &amp; Audit</strong>
              </div>
            </div>
          </div>

          <form className="auth-panel" onSubmit={auth}>
            <div className="panel-title-bar">
              <span className="mono-meta">{isRegister ? 'NEW OPERATOR' : 'OPERATOR ACCESS'}</span>
              <h2>{isRegister ? 'Create account' : 'Sign in'}</h2>
            </div>

            {isRegister && (
              <label className="field">
                <span>Full name</span>
                <input
                  placeholder="Asha Patel"
                  value={name}
                  onChange={e => setName(e.target.value)}
                  required
                />
              </label>
            )}

            <label className="field">
              <span>Email</span>
              <input
                placeholder="asha@company.com"
                value={email}
                onChange={e => setEmail(e.target.value)}
                type="email"
                autoComplete="email"
                required
              />
            </label>

            <label className="field">
              <span>Password</span>
              <input
                placeholder="8+ characters"
                value={password}
                onChange={e => setPassword(e.target.value)}
                type="password"
                minLength={8}
                autoComplete={isRegister ? 'new-password' : 'current-password'}
                required
              />
            </label>

            <button type="submit" className="btn-accent">
              {isRegister ? 'Initialize workspace' : 'Connect to console'}
            </button>

            <button
              type="button"
              className="btn-text"
              onClick={() => {
                setIsRegister(!isRegister);
                dismissNotice();
              }}
            >
              {isRegister ? 'Already registered? Sign in' : 'Need an account? Register'}
            </button>

            {notice && <small className={`form-notice${noticeError ? ' error' : ''}`}>{notice}</small>}
          </form>
        </section>
      </main>
    );
  }

  // ── Authenticated Console ────────────────────────────────────────────────
  const currentAgentObj = AGENT_CHIPS.find(a => a.id === selectedAgent);

  return (
    <main className="console-app">
      <div className="console-grain" aria-hidden="true" />

      {/* ── Top Hardware Console Bar ── */}
      <header className="topbar">
        <div className="topbar-left">
          <div className="brand-lockup">
            <span className="status-led" aria-hidden="true" />
            <span className="brand-name">RAGFLOW</span>
          </div>
          <nav className="top-nav" aria-label="Primary navigation">
            {NAV_ITEMS.map(item => (
              <button
                key={item.id}
                className={page === item.id ? 'selected' : ''}
                onClick={() => navigate(item.id)}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>

        <div className="topbar-right">
          {user && (
            <span className="operator-pill">
              <span className="mono-meta">{user.role.toUpperCase()}</span>
              <span>{user.name}</span>
            </span>
          )}
          <button className="btn-ghost" onClick={signOut}>
            Sign out
          </button>
        </div>
      </header>

      <section className="workspace">
        <div className="workspace-head">
          <div>
            <span className="mono-meta">
              {page === 'Chat' && 'CH-01 // MULTI-AGENT QUERY STREAM'}
              {page === 'Documents' && 'CH-02 // TENANT DOCUMENT CORPUS'}
              {page === 'Analytics' && 'CH-03 // SYSTEM TELEMETRY'}
              {page === 'Settings' && 'CH-04 // SECURITY & SESSION'}
            </span>
            <h1>
              {page === 'Chat' && 'Command Console'}
              {page === 'Documents' && 'Indexed Files'}
              {page === 'Analytics' && 'Telemetry'}
              {page === 'Settings' && 'System Policy'}
            </h1>
          </div>

          {page === 'Chat' && (
            <form className="upload" onSubmit={upload}>
              <input
                name="file"
                type="file"
                accept=".txt,.md,.csv,.json,.pdf,.docx,.xlsx"
                disabled={uploading}
                aria-label="Select file to index"
              />
              <button type="submit" className="btn-secondary" disabled={uploading}>
                {uploading ? 'Indexing…' : 'Index file'}
              </button>
            </form>
          )}
        </div>

        {notice && (
          <div className={`notice${noticeError ? ' error' : ''}`} role="status">
            <span>{notice}</span>
            <button className="notice-close" onClick={dismissNotice} title="Dismiss">
              ×
            </button>
          </div>
        )}

        {/* ── Chat Console ── */}
        {page === 'Chat' && (
          <>
            <div className="messages">
              {!messages.length && (
                <div className="empty-console">
                  <div className="cal-badge">STANDBY · 9 AGENTS READY</div>
                  <h2>Select a preset below or run Auto Supervisor.</h2>
                  <p>
                    Upload PDFs, Word docs, Excel sheets, or CSVs using <strong>Index file</strong> above. Queries automatically cross-check documents, SQL sales tables, and the org graph.
                  </p>
                </div>
              )}

              {messages.map((m, i) => (
                <article key={i} className={`msg-block ${m.role}`}>
                  <div className="msg-header">
                    <span className="msg-sender">{m.role === 'user' ? 'OPERATOR' : 'RESPONSE'}</span>
                    {m.role === 'assistant' && (
                      <div className="msg-meta">
                        {m.confidence !== undefined && (
                          <div className="confidence-meter" title={`Confidence: ${Math.round((m.confidence ?? 0) * 100)}%`}>
                            <span>CONF {Math.round((m.confidence ?? 0) * 100)}%</span>
                            <div className="meter-track">
                              <div
                                className="meter-fill"
                                style={{ width: `${Math.min(100, Math.round((m.confidence ?? 0) * 100))}%` }}
                              />
                            </div>
                          </div>
                        )}
                        <span className="msg-agent-tag">
                          {(m.agent_id || selectedAgent).replace(/_/g, ' ')}
                        </span>
                      </div>
                    )}
                  </div>

                  <div className="msg-content">
                    {m.content.split('\n').map((line, idx) => {
                      const trimmed = line.trim();
                      if (!trimmed) return <div key={idx} className="line-gap" />;
                      if (trimmed.startsWith('### ')) {
                        return <h4 key={idx}>{trimmed.slice(4)}</h4>;
                      }
                      if (trimmed.startsWith('• ') || trimmed.startsWith('- ')) {
                        return (
                          <div key={idx} className="bullet-line">
                            <span className="bullet-mark">›</span>
                            <span>{trimmed.slice(2)}</span>
                          </div>
                        );
                      }
                      return <p key={idx}>{line}</p>;
                    })}
                  </div>

                  {m.role === 'assistant' && m.citations && m.citations.length > 0 && (
                    <div className="msg-citations">
                      <span className="mono-meta">SOURCES</span>
                      {m.citations.map((c, j) => (
                        <span key={j} className="citation-chip" title={`Score: ${c.score}`}>
                          {c.source || 'unknown'}
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              ))}

              {busy && (
                <article className="msg-block assistant">
                  <div className="msg-header">
                    <span className="msg-sender">RESPONSE</span>
                    <span className="msg-agent-tag">{selectedAgent.replace(/_/g, ' ')}</span>
                  </div>
                  <div className="typing" aria-label="Processing query">
                    <span />
                    <span />
                    <span />
                  </div>
                </article>
              )}
              <div ref={messagesEndRef} />
            </div>

            {/* Sticky hardware preset bar + command input */}
            <div className="composer-deck">
              <div className="agent-preset-bar" role="group" aria-label="Agent presets">
                {AGENT_CHIPS.map(a => (
                  <button
                    key={a.id}
                    type="button"
                    className={`preset-btn${selectedAgent === a.id ? ' active' : ''}`}
                    onClick={() => setSelectedAgent(a.id)}
                  >
                    <span className="preset-code">{a.code}</span>
                    <span>{a.name}</span>
                  </button>
                ))}
              </div>

              {selectedAgent !== 'supervisor' && currentAgentObj && (
                <div className="active-preset-strip">
                  <span>
                    LOCKED PRESET: <strong>{currentAgentObj.code} — {currentAgentObj.name}</strong>
                  </span>
                  <button type="button" onClick={() => setSelectedAgent('supervisor')}>
                    Return to Supervisor
                  </button>
                </div>
              )}

              <form className="composer" onSubmit={ask}>
                <input
                  value={query}
                  onChange={e => setQuery(e.target.value)}
                  placeholder={AGENT_PLACEHOLDERS[selectedAgent] || 'Enter command or question…'}
                  disabled={busy}
                />
                <button type="submit" className="btn-accent" disabled={busy || !query.trim()}>
                  Run
                </button>
              </form>
            </div>

            {agentRuns.length > 0 && (
              <div className="runs-section">
                <div className="runs-head">
                  <h3>Execution Log</h3>
                  <span className="mono-meta">LAST {Math.min(5, agentRuns.length)} RUNS</span>
                </div>
                <div className="runs-list">
                  {agentRuns.slice(0, 5).map(r => (
                    <div className="run-row" key={r.id}>
                      <span className="run-agent">{(r.agent_id || 'supervisor').replace(/_/g, ' ')}</span>
                      <span className="run-query" title={r.query}>
                        {r.query}
                      </span>
                      <span className="run-latency">{r.latency_ms} ms</span>
                      <span className="run-time">{parseIsoDate(r.created_at)?.toLocaleTimeString() || '—'}</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}

        {/* ── Documents page ── */}
        {page === 'Documents' && (
          <div className="surface-panel">
            <div className="surface-head">
              <h2>Corpus ({docs.length})</h2>
              <span className="mono-meta">USER-ISOLATED STORAGE</span>
            </div>
            {docs.length ? (
              docs.map((d, idx) => (
                <div className="doc-row" key={d.id}>
                  <span className="doc-idx">{String(idx + 1).padStart(2, '0')}</span>
                  <span className="doc-meta">
                    <b>{d.filename}</b>
                    <small>
                      {d.status.toUpperCase()} · {parseIsoDate(d.created_at)?.toLocaleString() || '—'}
                    </small>
                  </span>
                  <button className="btn-danger" onClick={() => remove(d.id)}>
                    Delete
                  </button>
                </div>
              ))
            ) : (
              <div className="empty-panel">
                <p>No documents indexed in this workspace yet.</p>
                <p>
                  Switch to <strong>Console</strong> and use <strong>Index file</strong> to upload PDF, DOCX, XLSX, CSV, or Markdown files.
                </p>
              </div>
            )}
          </div>
        )}

        {/* ── Analytics page ── */}
        {page === 'Analytics' && (
          <div className="telemetry-grid">
            <div className="telemetry-row-top">
              <div className="telemetry-cell lead">
                <span className="mono-meta">01 // TOTAL QUERIES</span>
                <div className="big-metric">{stats?.queries ?? '—'}</div>
                <p>Agent dispatches recorded across this workspace.</p>
              </div>
              <div className="telemetry-cell">
                <span className="mono-meta">02 // SUCCESS RATE</span>
                <div className="big-metric accent">{stats?.success_rate ?? 0}%</div>
                <div className="meter-track wide">
                  <div className="meter-fill" style={{ width: `${stats?.success_rate ?? 0}%` }} />
                </div>
              </div>
            </div>
            <div className="telemetry-row-bottom">
              <div className="telemetry-cell">
                <span className="mono-meta">03 // INDEXED DOCS</span>
                <div className="mid-metric">{stats?.documents ?? '—'}</div>
              </div>
              <div className="telemetry-cell">
                <span className="mono-meta">04 // ACTIVE AGENTS</span>
                <div className="mid-metric">{stats?.active_agents ?? '—'}</div>
              </div>
              <div className="telemetry-cell">
                <span className="mono-meta">05 // AVG LATENCY</span>
                <div className="mid-metric">{stats?.average_latency_ms ?? 0} ms</div>
              </div>
            </div>
          </div>
        )}

        {/* ── Settings page ── */}
        {page === 'Settings' && (
          <div className="surface-panel">
            <div className="surface-head">
              <h2>Active Guardrails</h2>
              <span className="mono-meta">ENFORCED</span>
            </div>
            <p className="settings-copy">
              JWT bearer verification, per-user document isolation, read-only SQL &amp; Cypher guards, pre-ingestion prompt-injection screening, and relational audit logging are active. Service endpoints and Gemini credentials are loaded from <code>.env</code>.
            </p>
            {user && (
              <div className="doc-row">
                <span className="doc-idx">OP</span>
                <span className="doc-meta">
                  <b>{user.name}</b>
                  <small>Role: {user.role}</small>
                </span>
                <button className="btn-ghost" onClick={signOut}>
                  Sign out
                </button>
              </div>
            )}
          </div>
        )}
      </section>
    </main>
  );
}

createRoot(document.getElementById('root')!).render(<App />);
