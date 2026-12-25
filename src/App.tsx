import { useCallback, useEffect, useState } from 'react';
import { api, download, fileData } from './api';
import { Dialog } from './Dialog';
import { DraftEditor } from './DraftEditor';
import { exportNotebook } from './exports';
import { compileSpec } from './math';
import { NotebookPreview } from './NotebookPreview';
import { ReferenceEditor } from './ReferenceEditor';
import { DEFAULT_PAPER, PAPER_THEMES, paperThemeOf, type Health, type Job, type Notebook, type NotebookSummary, type PageSpec, type Paper, type PaperTheme, type Profile } from './model';

type Tab = 'compose' | 'style' | 'saved';
const message = (reason: unknown) => reason instanceof Error ? reason.message : 'The request could not be completed.';

export default function App() {
  const [connected, setConnected] = useState(false);
  const [connecting, setConnecting] = useState(true);
  const [pairCode, setPairCode] = useState('');
  const [health, setHealth] = useState<Health | null>(null);
  const [profiles, setProfiles] = useState<Profile[]>([]);
  const [profileId, setProfileId] = useState('');
  const [notebooks, setNotebooks] = useState<NotebookSummary[]>([]);
  const [tab, setTab] = useState<Tab>('compose');
  const [paper, setPaper] = useState<Paper>(DEFAULT_PAPER);
  const [prompt, setPrompt] = useState('');
  const [draft, setDraft] = useState<PageSpec | null>(null);
  const [notebook, setNotebook] = useState<Notebook | null>(null);
  const [pageIndex, setPageIndex] = useState(0);
  const [selectedBlock, setSelectedBlock] = useState('');
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [referenceMode, setReferenceMode] = useState<'image' | 'draw' | null>(null);
  const [profileDialog, setProfileDialog] = useState(false);
  const [profileName, setProfileName] = useState('My handwriting');
  const [variation, setVariation] = useState(0.65);
  const [penWidth, setPenWidth] = useState(1.15);
  const [tableBorders, setTableBorders] = useState<'open' | 'full' | 'horizontal' | 'minimal'>('open');
  const [treeOrientation, setTreeOrientation] = useState<'top-down' | 'left-right'>('top-down');
  const [treeNodeShape, setTreeNodeShape] = useState<'none' | 'underline' | 'box' | 'pill' | 'circle'>('underline');
  const [settings, setSettings] = useState(false);
  const [pairing, setPairing] = useState('');
  const [format, setFormat] = useState('slate');
  const [mobilePanel, setMobilePanel] = useState(true);
  const profile = profiles.find(item => item.id === profileId) || null;
  const generating = job?.state === 'running' || job?.state === 'queued';
  useEffect(() => {
    setProfileName(profile?.name || 'My handwriting');
    setVariation(profile?.style.variation ?? 0.65);
    setPenWidth(profile?.style.width ?? 1.15);
    setTableBorders(profile?.layoutStyle?.table_borders ?? 'open');
    setTreeOrientation(profile?.layoutStyle?.tree_orientation ?? 'top-down');
    setTreeNodeShape(profile?.layoutStyle?.tree_node_shape ?? 'underline');
  }, [profile?.id, profile?.name, profile?.style.variation, profile?.style.width, profile?.layoutStyle?.table_borders, profile?.layoutStyle?.tree_orientation, profile?.layoutStyle?.tree_node_shape]);

  const connect = useCallback(async (code?: string) => {
    setConnecting(true); setError('');
    try {
      let state: Health;
      if (code) { await api('/session', { code }); state = await api<Health>('/health'); }
      else {
        try { state = await api<Health>('/health'); }
        catch { await api('/session', {}); state = await api<Health>('/health'); }
      }
      const [styles, saved] = await Promise.all([api<Profile[]>('/profiles'), api<NotebookSummary[]>('/notebooks')]);
      setHealth(state); setProfiles(styles); setNotebooks(saved); setProfileId(current => styles.some(item => item.id === current) ? current : styles[0]?.id || ''); setConnected(true);
    } catch (reason) { setError(message(reason)); }
    finally { setConnecting(false); }
  }, []);
  useEffect(() => { void connect(); }, [connect]);
  useEffect(() => {
    if (!connected) return;
    const timer = setInterval(() => { void api<Health>('/health').then(setHealth).catch(() => {}); }, 30000);
    return () => clearInterval(timer);
  }, [connected]);

  useEffect(() => {
    if (!job || !generating) return;
    let active = true, timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await api<Job>(`/jobs/${job!.id}`);
        if (!active) return;
        if (next.state === 'completed' && next.notebookId) {
          const [saved, summaries] = await Promise.all([api<Notebook>(`/notebooks/${next.notebookId}`), api<NotebookSummary[]>('/notebooks')]);
          if (!active) return;
          setNotebook(saved); setPageIndex(0); setSelectedBlock(''); setNotice('Notebook saved on this computer.');
          setNotebooks(summaries);
        } else if (next.state === 'failed') setError(next.message);
        else if (next.state === 'canceled') setNotice('Generation canceled. Your saved notebook is unchanged.');
        else timer = setTimeout(() => void poll(), 600);
        setJob(next);
      } catch (reason) {
        if (active) { setError(`Connection interrupted: ${message(reason)} The job remains on the computer. Reconnecting…`); timer = setTimeout(() => void poll(), 2500); }
      }
    }
    timer = setTimeout(() => void poll(), 150);
    return () => { active = false; clearTimeout(timer); };
  }, [job?.id, generating]);

  function updateProfile(updated: Profile) {
    setProfiles(before => before.some(item => item.id === updated.id) ? before.map(item => item.id === updated.id ? updated : item) : [...before, updated]);
    setProfileId(updated.id); setNotice('Handwriting profile saved.');
  }

  async function createProfile() {
    setBusy('profile'); setError('');
    try { updateProfile(await api<Profile>('/profiles', { name: profileName })); setProfileDialog(false); setTab('style'); }
    catch (reason) { setError(message(reason)); }
    finally { setBusy(''); }
  }

  async function restoreProfile(file?: File) {
    if (!file) return;
    setBusy('import'); setError('');
    try {
      if (file.size > 120_000_000) throw new Error('Choose a profile backup below 120 MB.');
      const data = (await fileData(file)).split(',')[1];
      updateProfile(await api<Profile>('/profiles/import', { data })); setTab('style');
    } catch (reason) { setError(message(reason)); }
    finally { setBusy(''); }
  }

  async function compose() {
    setBusy('compose'); setError(''); setNotice('');
    try {
      const result = await api<{ spec: PageSpec; source: string; message: string }>('/compose', { prompt, paper, previous: draft });
      setDraft(result.spec); setNotice(result.source === 'direct' ? 'Direct input ready for review.' : result.message);
    } catch (reason) { setError(message(reason)); }
    finally { setBusy(''); }
  }

  async function write(selected = false) {
    if (!profile || !draft) return;
    setBusy('prepare'); setError(''); setNotice('');
    try {
      const spec = selected && notebook ? notebook.spec : await compileSpec({ ...draft, paper });
      const result = await api<Job>('/jobs', { profileId: selected && notebook ? notebook.generation.profileId : profile.id, spec,
        ...(selected && notebook ? { notebookId: notebook.id, blockId: selectedBlock } : {}) });
      setJob(result);
    } catch (reason) { setError(message(reason)); }
    finally { setBusy(''); }
  }

  async function openNotebook(id: string) {
    setBusy('open'); setError('');
    try {
      const saved = await api<Notebook>(`/notebooks/${id}`); setNotebook(saved); setDraft(saved.spec); setPaper(saved.spec.paper);
      setPageIndex(0); setSelectedBlock(''); setProfileId(saved.generation.profileId); setJob(null); setTab('compose'); setMobilePanel(false); setNotice('Saved strokes opened.');
    } catch (reason) { setError(message(reason)); }
    finally { setBusy(''); }
  }

  async function exportPage() {
    if (!notebook) return;
    setBusy('export'); setError('');
    try {
      if (format === 'slate' || format === 'source') await download(`/notebooks/${notebook.id}/${format}`, `${notebook.title}.${format === 'slate' ? 'slate-notebook' : 'nhnotebook'}`);
      else await exportNotebook(notebook, format, pageIndex);
      setNotice('Export prepared.');
    } catch (reason) { setError(message(reason)); }
    finally { setBusy(''); }
  }

  return <div className="app-shell">
    <header className="app-header"><a href="/" className="brand" aria-label="NaturalHandwriting home"><img src="/favicon.svg" alt="" width="30" height="30" /><span>Natural<span className="brand-light">Handwriting</span></span></a>
      <button className="quiet status-button" onClick={() => setSettings(true)} disabled={!connected}>{connected ? health?.handwriting.ready && health.chat.ready ? 'Local models ready' : 'Model setup' : 'Connecting…'}<span aria-hidden="true">↗</span></button>
    </header>
    {!connected ? <main className="connection-screen"><h1>{connecting ? 'Connecting to your pen…' : 'Connect to your computer'}</h1>
      <p>The app runs on the computer that stores your references and local models.</p>
      {error && <p className="error" role="alert">{error}</p>}
      <form onSubmit={event => { event.preventDefault(); void connect(pairCode || undefined); }}>
        <label>Pairing code<input inputMode="numeric" autoComplete="one-time-code" maxLength={6} pattern="[0-9]{6}" value={pairCode} onChange={event => setPairCode(event.target.value.replace(/\D/g, ''))} placeholder="Six digits from your computer" /></label>
        <button className="primary" disabled={connecting}>{connecting ? 'Connecting…' : pairCode ? 'Pair device' : 'Reconnect'}</button>
      </form><p className="helper">On a tablet, open this computer’s LAN address and enter the code shown in Model setup.</p>
    </main> : <>
      <nav className="mobile-switch" aria-label="Workspace view"><button aria-pressed={mobilePanel} onClick={() => setMobilePanel(true)}>Controls</button><button aria-pressed={!mobilePanel} onClick={() => setMobilePanel(false)}>Paper preview</button></nav>
      <main className={`workspace ${mobilePanel ? 'show-controls' : 'show-preview'}`}>
        <aside className="control-panel" aria-label="Notebook controls">
          <nav className="panel-tabs" aria-label="Notebook tools">{(['compose', 'style', 'saved'] as Tab[]).map(value => <button key={value} aria-current={tab === value ? 'page' : undefined} onClick={() => setTab(value)}>{value === 'compose' ? 'Compose' : value === 'style' ? 'Your style' : 'Saved'}</button>)}</nav>
          <div className="panel-content">
            {tab !== 'saved' && <div className="profile-select"><label>Handwriting profile<select value={profileId} onChange={event => setProfileId(event.target.value)} disabled={generating || !!busy}><option value="" disabled>Choose your handwriting</option>{profiles.map(item => <option key={item.id} value={item.id}>{item.name}</option>)}</select></label><button className="quiet small" aria-label="Create handwriting profile" disabled={generating || !!busy} onClick={() => { setProfileName('My handwriting'); setProfileDialog(true); }}>New</button></div>}
            {tab === 'compose' && <>
              {!profile?.references.length && <div className="onboarding"><h2>First, teach it your handwriting.</h2><p>A photo or scan of a few handwritten lines is enough to start.</p><button onClick={() => profile ? setReferenceMode('image') : setProfileDialog(true)}>{profile ? 'Add reference image' : 'Create a profile'}</button></div>}
              <div className="paper-options"><label>Paper<select value={paper.style} disabled={generating} onChange={event => setPaper({ ...paper, style: event.target.value as Paper['style'] })}><option value="lined">Lined</option><option value="grid">Boxed</option><option value="blank">Blank</option><option value="dot">Dotted</option></select></label><label>Color<select value={paperThemeOf(paper)} disabled={generating} onChange={event => { const theme = PAPER_THEMES[event.target.value as PaperTheme]; setPaper({ ...paper, color: theme.color, lineColor: theme.lineColor }); }}><option value="yellow">Yellow</option><option value="white">White</option></select></label><label>Spacing<input type="number" min={8} max={100} value={paper.spacing} disabled={generating} onChange={event => setPaper({ ...paper, spacing: Number(event.target.value) })} /><span className="unit">px</span></label></div>
              {notebook && JSON.stringify(notebook.spec.paper) !== JSON.stringify(paper) && <p className="helper">These paper settings apply when you write the next notebook.</p>}
              <form className="compose-form" onSubmit={event => { event.preventDefault(); void compose(); }}>
                <label htmlFor="instruction">What should the pen write?</label><textarea id="instruction" value={prompt} maxLength={12000} rows={5} onChange={event => setPrompt(event.target.value)} disabled={!!busy || generating} placeholder={'Write my notes about quadratic functions. Add y = x² and a graph from -5 to 5.'} />
                <div className="compose-actions"><button className="primary" disabled={!prompt.trim() || !!busy || generating}>{busy === 'compose' ? 'Composing…' : 'Compose page'}</button><button type="button" className="quiet" disabled={generating || !!busy} onClick={() => { setDraft({ title: 'Untitled notebook', paper, blocks: [{ id: crypto.randomUUID(), kind: 'text', text: '' }] }); setError(''); }}>Edit directly</button></div>
              </form>
              <details className="direct-help"><summary>Direct input and examples</summary><p className="helper">Direct commands work without a chat model.</p>{['/text Catatan hari ini', '/math \\frac{dy}{dx} = 2x', '/plot sin(x)', '/table Topic | Note\nVectors | Direction\nTrees | Hierarchy', '/tree Main Idea > Subtopic A, Subtopic B', '/diagram arrow'].map(example => <button className="example" key={example} onClick={() => setPrompt(example)} disabled={generating || !!busy}>{example.split('\n')[0]}</button>)}</details>
              {draft && <><DraftEditor spec={draft} onChange={setDraft} disabled={!!busy || generating} />
                {!health?.handwriting.ready && <p className="helper">The neural pen needs model setup before it can write new text. Graphs, unlabeled diagrams, and recorded marks can be generated now.</p>}
                <button className="primary write-button" disabled={!!busy || generating || !profile?.references.length || !draft.blocks.length} onClick={() => void write()}>{busy === 'prepare' ? 'Preparing page…' : 'Write in my handwriting'}</button>
                {selectedBlock && notebook && <button className="regenerate-button" disabled={!!busy || generating} onClick={() => void write(true)}>Regenerate selected block</button>}
              </>}
            </>}
            {tab === 'style' && <>
              <div className="section-intro"><h2>Your pen, learned from examples.</h2><p>Use complete text lines for your writing style and labeled crops for your math marks.</p></div>
              {profile ? <>
                <div className="button-row"><button className="primary" onClick={() => setReferenceMode('image')} disabled={generating || !!busy}>Add images</button><button onClick={() => setReferenceMode('draw')} disabled={generating || !!busy}>Record sample</button></div>
                <p className="helper">{profile.references.length} {profile.references.length === 1 ? 'reference' : 'references'}. {profile.motionSource === 'recorded' ? 'Includes recorded motion.' : 'Motion will be inferred from images.'}</p>
                <div className="reference-list">{profile.references.map(reference => <figure key={reference.id}><img src={`/api/profiles/${profile.id}/references/${reference.id}/preview`} alt={reference.label || `${reference.kind} handwriting reference`} loading="lazy" /><figcaption><span>{reference.name}</span><small>{reference.kind === 'symbol' ? `Symbol: ${reference.label}` : reference.kind === 'drawing' ? 'Drawing reference' : 'Text reference'}{reference.motionSource === 'recorded' ? ' · recorded' : ''}</small></figcaption></figure>)}</div>
                {!profile.references.length && <p className="empty-inline">Your references will appear here. Start with one clear page of your handwriting.</p>}
                <details className="profile-options"><summary>Profile & layout options</summary>
                  <label>Profile name<input value={profileName} maxLength={100} onChange={event => setProfileName(event.target.value)} /></label>
                  <label>Natural randomness ({Math.round(variation * 100)}%)<input type="range" min="0" max="1.8" step="0.05" value={variation} onChange={event => setVariation(Number(event.target.value))} /></label>
                  <label>Pen thickness ({penWidth.toFixed(2)}×)<input type="range" min="0.4" max="2.2" step="0.05" value={penWidth} onChange={event => setPenWidth(Number(event.target.value))} /></label>
                  <div className="field-grid">
                    <label>Default table style<select value={tableBorders} onChange={event => setTableBorders(event.target.value as typeof tableBorders)}><option value="open">Open cross-bars</option><option value="full">Full grid</option><option value="horizontal">Horizontal rules</option><option value="minimal">Header line only</option></select></label>
                    <label>Default tree flow<select value={treeOrientation} onChange={event => setTreeOrientation(event.target.value as typeof treeOrientation)}><option value="top-down">Top-down</option><option value="left-right">Left-to-right</option></select></label>
                  </div>
                  <label>Default tree node<select value={treeNodeShape} onChange={event => setTreeNodeShape(event.target.value as typeof treeNodeShape)}><option value="underline">Underline</option><option value="none">Plain text</option><option value="box">Box</option><option value="pill">Pill</option><option value="circle">Circle</option></select></label>
                  <div className="button-row">
                    <button disabled={!!busy || generating} onClick={async () => { setBusy('rename'); try { updateProfile(await api<Profile>(`/profiles/${profile.id}`, { name: profileName, style: { variation, width: penWidth }, layoutStyle: { table_borders: tableBorders, tree_orientation: treeOrientation, tree_node_shape: treeNodeShape } }, 'PATCH')); } catch (reason) { setError(message(reason)); } finally { setBusy(''); } }}>Save name & style</button>
                    <button disabled={!!busy || generating} onClick={() => { void download(`/profiles/${profile.id}/backup`, profile.name + '.nhprofile').catch(reason => setError(message(reason))); }}>Back up profile</button>
                    <button disabled={!!busy || generating || !profile.references.length} onClick={() => { void download(`/profiles/${profile.id}/colab-bundle`, profile.name + '-colab-bundle.zip').catch(reason => setError(message(reason))); }}>Export Colab dataset</button>
                  </div>
                  <label className="file-field">Import Colab checkpoint (.pt)<input type="file" accept=".pt" disabled={!!busy || generating} onChange={async event => {
                    const file = event.target.files?.[0]; event.target.value = '';
                    if (!file) return;
                    setBusy('checkpoint'); setError('');
                    try {
                      if (file.size > 64_000_000) throw new Error('Choose a checkpoint below 64 MB.');
                      const data = (await fileData(file)).split(',')[1];
                      await api(`/profiles/${profile.id}/checkpoint`, { data });
                      setNotice('Colab personal stroke checkpoint imported.');
                    } catch (reason) { setError(message(reason)); }
                    finally { setBusy(''); }
                  }} /></label>
                </details>
              </> : <button className="primary" onClick={() => setProfileDialog(true)}>Create a profile</button>}
              <label className="file-field restore-field">Restore a profile backup<input type="file" accept=".nhprofile" disabled={!!busy || generating} onChange={event => { void restoreProfile(event.target.files?.[0]); event.target.value = ''; }} /></label>
            </>}
            {tab === 'saved' && <><div className="section-intro"><h2>Saved notebooks</h2><p>Your generated strokes stay exactly as they were written.</p></div>
              {notebooks.length ? <div className="saved-list">{notebooks.map(item => <button className="saved-notebook" key={item.id} disabled={!!busy || generating} onClick={() => void openNotebook(item.id)}><span>{item.title}</span><small>{item.pageCount} {item.pageCount === 1 ? 'page' : 'pages'} · {new Date(item.updatedAt).toLocaleDateString()}</small><span aria-hidden="true">→</span></button>)}</div> : <p className="empty-inline">Write your first page to create a notebook. Completed pages are saved automatically.</p>}
            </>}
            {error && <div className="feedback error" role="alert"><p>{error}</p><button className="quiet" onClick={() => setError('')}>Dismiss</button></div>}
            {notice && <p className="feedback notice" role="status">{notice}</p>}
            {job && <div className="job-status" aria-live="polite"><div className="button-row"><span>{job.message}</span>{generating && <button className="quiet" onClick={() => { void api<Job>(`/jobs/${job.id}/cancel`, {}).then(setJob).catch(reason => setError(message(reason))); }}>Cancel</button>}</div>{generating && <><progress value={job.progress} max={1} /><p className="helper">The computer is generating strokes. You can leave this tab open.</p></>}</div>}
          </div>
          <footer className="panel-footer"><span>Local to your computer</span><button className="quiet" onClick={() => setSettings(true)}>Setup & pairing</button></footer>
        </aside>
        <section className="preview-panel" aria-label="Notebook preview">
          <div className="notebook-toolbar"><div><h1>{notebook?.title || 'A page in your own hand'}</h1><span className="helper">{notebook ? `Saved revision ${notebook.revision}` : 'Text, equations, and drawings on one page'}</span></div><div className="export-controls"><label><span className="visually-hidden">Export format</span><select value={format} onChange={event => setFormat(event.target.value)} disabled={!notebook || !!busy}><option value="slate">Slate notebook</option><option value="source">Source notebook</option><option value="svg">SVG page</option><option value="png">PNG page</option><option value="pdf">PDF notebook</option></select></label><button disabled={!notebook || !!busy || generating} onClick={() => void exportPage()}>{busy === 'export' ? 'Exporting…' : 'Export'}</button></div></div>
          <NotebookPreview notebook={notebook} paper={paper} pageIndex={pageIndex} onPage={setPageIndex} selectedBlock={selectedBlock} onSelectBlock={setSelectedBlock} busy={!!busy || generating} />
          {notebook?.generation.warnings.length ? <details className="generation-notes"><summary>Review {notebook.generation.warnings.length} provisional {notebook.generation.warnings.length === 1 ? 'mark' : 'marks'}</summary>{notebook.generation.warnings.map(warning => <p className="helper" key={warning}>{warning}</p>)}</details> : null}
        </section>
      </main>
    </>}
    {profileDialog && <Dialog title="Create a handwriting profile" onClose={() => setProfileDialog(false)} busy={busy === 'profile'}><form className="dialog-content" onSubmit={event => { event.preventDefault(); void createProfile(); }}><label>Profile name<input data-autofocus value={profileName} maxLength={100} onChange={event => setProfileName(event.target.value)} /></label><p className="helper">Keep your reference images, symbols, and recorded samples together in one profile.</p><button className="primary" disabled={!!busy || !profileName.trim()}>{busy === 'profile' ? 'Creating…' : 'Create profile'}</button>{error && <p className="error" role="alert">{error}</p>}</form></Dialog>}
    {referenceMode && profile && <ReferenceEditor profile={profile} mode={referenceMode} onClose={() => setReferenceMode(null)} onSaved={updateProfile} />}
    {settings && <Dialog title="Local models & devices" onClose={() => setSettings(false)}><div className="dialog-content"><p className="muted">The computer processes reference images and generates handwriting locally.</p><dl className="model-status"><div><dt>Handwriting engine</dt><dd>{health?.handwriting.ready ? 'Ready' : 'Setup required'}</dd></div><div><dt>Local chat & vision</dt><dd>{health?.chat.ready ? 'Ready' : health?.chat.connected ? 'Download qwen3-vl:4b' : 'Start Ollama'}</dd></div></dl>
      {health?.handwriting.checkpoint && !health.handwriting.verified && <p className="helper">Model files are present. Run setup to verify the pen against the original model.</p>}
      <p>Run the setup script from the project folder, then refresh the model status.</p><pre className="setup-command">{navigator.userAgent.includes('Windows') ? '.\\scripts\\setup.ps1' : 'bash scripts/setup.sh'}</pre><p className="helper">Setup installs the Python runtime and downloads model files once. The app works offline afterward. Ollama must be installed for chat and image labeling.</p>
      <button onClick={() => { void api<Health>('/health').then(setHealth).catch(reason => setError(message(reason))); }}>Refresh model status</button>
      <h3>Use a tablet on the same network</h3><p className="helper">Start the service with <code>--lan</code>, open the computer’s IP address on port 8765, and pair the tablet with a temporary code.</p>
      <button disabled={!health?.lan} onClick={() => { void api<{ code: string }>('/pairing', {}).then(result => setPairing(result.code)).catch(reason => setError(message(reason))); }}>Create pairing code</button>{pairing && <p className="pair-code" role="status">{pairing}<small>One use, expires in five minutes</small></p>}{!health?.lan && <p className="helper">LAN access is currently off.</p>}
    </div></Dialog>}
  </div>;
}
