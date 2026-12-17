import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Plus,
  GitCompareArrows,
  Sun,
  Moon,
  FlaskConical,
  AlertTriangle,
  GripVertical,
  Languages,
  PanelLeftOpen,
} from 'lucide-react'
import type { RunSummary, WorkflowSnapshot } from './types'
import { api } from './lib/api'
import { UI_TEXT, type Locale } from './lib/i18n'
import { useMediaQuery } from './lib/useMediaQuery'
import { WorkbenchDialog } from './components/WorkbenchDialog'
import { RunOverview } from './components/RunOverview'
import { RunSidebar } from './components/RunSidebar'
import { PipelineStage } from './components/PipelineStage'
import { MetricTrajectory } from './components/MetricTrajectory'
import { StepInspector } from './components/StepInspector'
import { ExperimentBuilder } from './components/ExperimentBuilder'
import { CompareModal } from './components/CompareModal'
import { ArtifactModal } from './components/ArtifactModal'
import foxLogo from './assets/openrse_fox.svg'
import wordmarkBrown from './assets/openrse_wordmark_brown.svg'
import wordmarkWhite from './assets/openrse_wordmark_white.svg'

type InspectorTab = 'output' | 'input' | 'events' | 'checkpoint' | 'artifacts'

const PANES = {
  runs: { initial: 224, min: 200, max: 480 },
  inspector: { initial: 344, min: 300, max: 720 },
}
type Pane = keyof typeof PANES

function readInitialQuery() {
  const params = new URLSearchParams(window.location.search)
  return {
    run: params.get('run') || '',
    round: params.has('round') ? Number(params.get('round')) : null,
    node: params.get('node') || 'resolve_scope',
  }
}

function getRoundScore(snapshot: WorkflowSnapshot) {
  const { run, number, trends } = snapshot
  if (number === 0) return run.baseline ?? null
  // A probe is not comparable with the baseline. A group may have several formal candidates.
  const scores = trends
    .filter((point) => point.round === number && point.kind === 'formal' && point.status === 'success')
    .map((point) => point.metrics?.[run.metric])
    .filter((score): score is number => typeof score === 'number' && Number.isFinite(score))
  const best = run.direction === 'min' ? Math.min : Math.max
  return scores.length ? best(...scores) : null
}

export default function App() {
  const init = readInitialQuery()
  const [selectedRun, setSelectedRun] = useState<string>(init.run)
  const [selectedRound, setSelectedRound] = useState<number | null>(init.round)
  const [selectedNode, setSelectedNode] = useState<string>(init.node)
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('output')

  const [runs, setRuns] = useState<RunSummary[]>([])
  const [initialLoading, setInitialLoading] = useState(true)
  const [loadedSnapshot, setSnapshot] = useState<WorkflowSnapshot | null>(null)
  const snapshot = loadedSnapshot?.run.id === selectedRun ? loadedSnapshot : null
  const [errorBanner, setErrorBanner] = useState<string>('')
  const [nowSec, setNowSec] = useState<number>(() => Date.now() / 1000)

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const narrow = useMediaQuery('(max-width: 700px)')
  const [runsOpen, setRunsOpen] = useState(false)
  useEffect(() => {
    if (!narrow) setRunsOpen(false)
  }, [narrow])
  const [inspectorCollapsed, setInspectorCollapsed] = useState(false)
  const [widths, setWidths] = useState({ runs: PANES.runs.initial, inspector: PANES.inspector.initial })

  const [locale, setLocale] = useState<Locale>(() => {
    try {
      const saved = localStorage.getItem('openrse-locale')
      return saved === 'zh' ? 'zh' : 'en'
    } catch {
      return 'en'
    }
  })

  const [darkMode, setDarkMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem('openrse-theme') === 'dark'
    } catch {
      return false
    }
  })

  const [builderOpen, setBuilderOpen] = useState(false)
  const [compareOpen, setCompareOpen] = useState(false)
  const [stoppingRun, setStoppingRun] = useState<string | null>(null)
  const artifactReqId = useRef(0)

  const [artifactState, setArtifactState] = useState<{
    open: boolean
    filePath: string
    content: string
    partial: boolean
    loading: boolean
    error: string | null
  }>({
    open: false,
    filePath: '',
    content: '',
    partial: false,
    loading: false,
    error: null,
  })

  const [dragging, setDragging] = useState<Pane | null>(null)
  const [workflowStatus, setWorkflowStatus] = useState<'loading' | 'ready' | 'error'>('loading')
  // A cached snapshot can be displayed, but only a confirmed selection can act.
  const canAct = workflowStatus === 'ready' && snapshot?.detail.node === selectedNode &&
    (selectedRound === null || snapshot.number === selectedRound)
  const canStop = canAct && ['running', 'queued'].includes(snapshot.run.status) &&
    (!stoppingRun || stoppingRun === snapshot.run.id)

  const runsBusyRef = useRef(false)
  const wfReqIdRef = useRef(0)
  const wfBusyRef = useRef(false)
  const wfAbortRef = useRef<AbortController | null>(null)
  const wfCacheRef = useRef<Map<string, WorkflowSnapshot>>(new Map())
  const mainRef = useRef<HTMLElement>(null)
  const dragRef = useRef<{ pane: Pane; id: number; startX: number; startW: number; zoom: number } | null>(null)

  const t = UI_TEXT[locale]

  useEffect(() => {
    let link = document.querySelector<HTMLLinkElement>("link[rel='icon']")
    if (!link) {
      link = document.createElement('link')
      link.rel = 'icon'
      link.type = 'image/svg+xml'
      document.head.appendChild(link)
    }
    link.href = foxLogo
  }, [])

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode)
    try {
      localStorage.setItem('openrse-theme', darkMode ? 'dark' : 'light')
    } catch {
      // ignore
    }
  }, [darkMode])

  useEffect(() => {
    document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en'
    try {
      localStorage.setItem('openrse-locale', locale)
    } catch {
      // ignore
    }
  }, [locale])

  useEffect(() => {
    const p = new URLSearchParams()
    if (selectedRun) p.set('run', selectedRun)
    if (selectedRound !== null) p.set('round', String(selectedRound))
    if (selectedNode) p.set('node', selectedNode)
    const qs = p.toString()
    window.history.replaceState(null, '', qs ? `?${qs}` : window.location.pathname)
  }, [selectedRun, selectedRound, selectedNode])

  useEffect(() => {
    const id = window.setInterval(() => setNowSec(Date.now() / 1000), 1000)
    return () => window.clearInterval(id)
  }, [])

  function resizePane(pane: Pane, value: number) {
    const { min, max, initial } = PANES[pane]
    // Stop a wide sidebar from pushing the workflow out of view.
    const center = mainRef.current?.clientWidth
    const limit = center ? Math.max(initial, widths[pane] + center - 420) : max
    const width = Math.min(max, limit, Math.max(min, Math.round(value)))
    setWidths((prev) => prev[pane] === width ? prev : { ...prev, [pane]: width })
  }

  function resizeHandle(pane: Pane) {
    const left = pane === 'runs'
    const direction = left ? 1 : -1
    const hint = left ? t.resizeSidebarHint : t.resizeHint
    const { initial, min, max } = PANES[pane]
    return (
      <div
        role="separator"
        tabIndex={0}
        aria-label={hint}
        aria-orientation="vertical"
        aria-valuenow={widths[pane]}
        aria-valuemin={min}
        aria-valuemax={max}
        title={`${hint} · ${locale === 'en' ? 'Double-click to reset' : '双击恢复默认宽度'}`}
        className={`${left ? 'flex -mr-1.5' : 'hidden xl:flex'} relative z-10 w-1.5 items-center justify-center cursor-col-resize touch-none hover:bg-[var(--accent-soft)] transition-colors shrink-0 group`}
        style={{ backgroundColor: dragging === pane ? 'var(--accent-soft)' : undefined }}
        onPointerDown={(event) => {
          if (event.button !== 0 || dragRef.current) return
          event.currentTarget.setPointerCapture(event.pointerId)
          // Pointer coordinates are in viewport pixels, widths in zoomed layout pixels.
          const zoom = Number(getComputedStyle(document.getElementById('root')!).zoom) || 1
          dragRef.current = { pane, id: event.pointerId, startX: event.clientX, startW: widths[pane], zoom }
          setDragging(pane)
        }}
        onPointerMove={(event) => {
          const drag = dragRef.current
          if (drag?.pane !== pane || drag.id !== event.pointerId) return
          resizePane(pane, drag.startW + direction * (event.clientX - drag.startX) / drag.zoom)
        }}
        onLostPointerCapture={(event) => {
          if (dragRef.current?.id !== event.pointerId) return
          dragRef.current = null
          setDragging(null)
        }}
        onDoubleClick={() => resizePane(pane, initial)}
        onKeyDown={(event) => {
          if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
          event.preventDefault()
          event.stopPropagation()
          resizePane(pane, widths[pane] + direction * (event.key === 'ArrowRight' ? 10 : -10))
        }}
      >
        <GripVertical
          className={`w-3 h-3 transition-opacity ${dragging === pane ? 'opacity-100' : 'opacity-0 group-hover:opacity-100'}`}
          style={{ color: 'var(--accent)' }}
        />
      </div>
    )
  }

  // Independent lightweight runs list polling (never blocks round/node switches!)
  const refreshRuns = useCallback(async () => {
    if (runsBusyRef.current) return
    runsBusyRef.current = true
    try {
      const runList = await api.runs()
      setRuns(runList)
      setSelectedRun((prev) => prev || runList[0]?.id || '')
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err))
    } finally {
      runsBusyRef.current = false
      setInitialLoading(false)
    }
  }, [])

  useEffect(() => {
    refreshRuns()
    const id = window.setInterval(refreshRuns, 5000)
    return () => window.clearInterval(id)
  }, [refreshRuns])

  // Fast, abortable, SWR-cached workflow fetcher for instant round & node switching
  const fetchWorkflow = useCallback(
    async (
      targetRun: string,
      targetNode: string,
      targetRound: number | null,
      options?: { silent?: boolean },
    ) => {
      if (!targetRun) {
        setSnapshot(null)
        return
      }
      // A live poll must not supersede an unfinished foreground or polling request.
      if (options?.silent && wfBusyRef.current) return
      const cacheKey = `${targetRun}|${targetRound ?? 'latest'}|${targetNode}`
      if (!options?.silent) {
        wfAbortRef.current = new AbortController()
        setWorkflowStatus('loading')
        const cached = wfCacheRef.current.get(cacheKey)
        if (cached) setSnapshot(cached)
      }
      const reqId = ++wfReqIdRef.current
      wfBusyRef.current = true

      try {
        const wf = await api.workflow(
          targetRun,
          targetNode,
          targetRound,
          options?.silent ? undefined : wfAbortRef.current?.signal,
        )
        if (reqId !== wfReqIdRef.current) return
        // Store under both requested key and resolved round number key
        wfCacheRef.current.set(cacheKey, wf)
        wfCacheRef.current.set(`${targetRun}|${wf.number}|${targetNode}`, wf)
        if (wfCacheRef.current.size > 120) {
          const firstKey = wfCacheRef.current.keys().next().value
          if (firstKey) wfCacheRef.current.delete(firstKey)
        }
        setSnapshot(wf)
        setWorkflowStatus('ready')
        setErrorBanner('')
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return
        if (reqId === wfReqIdRef.current) {
          setWorkflowStatus('error')
          setErrorBanner(err instanceof Error ? err.message : String(err))
        }
      } finally {
        if (reqId === wfReqIdRef.current) {
          wfBusyRef.current = false
        }
      }
    },
    [],
  )

  // Immediate fetch when run, round, or node changes
  useEffect(() => {
    fetchWorkflow(selectedRun, selectedNode, selectedRound)
    return () => {
      wfAbortRef.current?.abort()
      wfReqIdRef.current++
    }
  }, [selectedRun, selectedNode, selectedRound, fetchWorkflow])

  // Background live poll for the currently viewed workflow (every 3s, silent)
  useEffect(() => {
    if (!selectedRun) return
    const id = window.setInterval(() => {
      fetchWorkflow(selectedRun, selectedNode, selectedRound, { silent: true })
    }, 3000)
    return () => window.clearInterval(id)
  }, [selectedRun, selectedNode, selectedRound, fetchWorkflow])

  // Idle prefetch of sibling rounds for the active run so Base/R1/R2 switches are 0ms!
  useEffect(() => {
    if (!snapshot || !selectedRun) return
    const missingRounds = snapshot.rounds.filter(
      (r) => r !== snapshot.number && !wfCacheRef.current.has(`${selectedRun}|${r}|${selectedNode}`),
    )
    if (missingRounds.length === 0) return
    let cancelled = false
    const timer = window.setTimeout(async () => {
      for (const r of missingRounds) {
        if (cancelled) break
        try {
          const wf = await api.workflow(selectedRun, selectedNode, r)
          if (!cancelled) {
            wfCacheRef.current.set(`${selectedRun}|${r}|${selectedNode}`, wf)
          }
        } catch {
          // ignore background prefetch errors
        }
      }
    }, 120)
    return () => {
      cancelled = true
      window.clearTimeout(timer)
    }
  }, [selectedRun, selectedNode, snapshot?.rounds?.join(','), snapshot?.number])

  const closeArtifact = () => {
    artifactReqId.current++
    setArtifactState((prev) => ({ ...prev, open: false }))
  }

  const handleSelectRun = (runId: string) => {
    setRunsOpen(false)
    if (runId !== selectedRun) {
      setWorkflowStatus('loading')
      setErrorBanner('')
      closeArtifact()
    }
    setSelectedRun(runId)
    setSelectedRound(null)
    setSelectedNode('resolve_scope')
  }

  const handleStop = async () => {
    if (!canStop || stoppingRun) return
    const selection = wfAbortRef.current?.signal
    setStoppingRun(snapshot.run.id)
    try {
      const res = await api.stop(snapshot.run.id)
      if (selection?.aborted) return
      setErrorBanner(res.message)
      await Promise.all([
        refreshRuns(),
        fetchWorkflow(selectedRun, selectedNode, selectedRound, { silent: true }),
      ])
    } catch (err) {
      if (!selection?.aborted) setErrorBanner(err instanceof Error ? err.message : String(err))
    } finally {
      setStoppingRun(null)
    }
  }

  const handlePreviewArtifact = async (filePath: string) => {
    if (!canAct || !snapshot) return
    const request = ++artifactReqId.current
    setArtifactState({
      open: true,
      filePath,
      content: '',
      partial: false,
      loading: true,
      error: null,
    })
    try {
      const res = await api.artifact(snapshot.run.id, filePath)
      if (request !== artifactReqId.current) return
      setArtifactState({
        open: true,
        filePath: res.path,
        content: res.text,
        partial: res.partial,
        loading: false,
        error: null,
      })
    } catch (err) {
      if (request !== artifactReqId.current) return
      setArtifactState((prev) => ({
        ...prev,
        loading: false,
        error: err instanceof Error ? err.message : String(err),
      }))
    }
  }

  const run = snapshot?.run
  const sidebar = (
    <RunSidebar
      runs={runs}
      selectedRunId={selectedRun}
      onSelectRun={handleSelectRun}
      collapsed={!narrow && sidebarCollapsed}
      width={narrow ? '100%' : widths.runs}
      onToggleCollapse={() => narrow ? setRunsOpen(false) : setSidebarCollapsed((c) => !c)}
      onNewExperiment={() => {
        setRunsOpen(false)
        setBuilderOpen(true)
      }}
      locale={locale}
    />
  )

  return (
    <div className="h-full flex flex-col overflow-hidden" style={dragging ? { cursor: 'col-resize', userSelect: 'none' } : undefined}>
      {/* Workbench navigation */}
      <header
        className="glass-bar h-14 px-3 sm:px-5 border-b flex items-center justify-between gap-2 shrink-0 z-20"
        style={{
          borderColor: 'var(--border-hairline)',
        }}
      >
        <div className="flex items-center gap-1 sm:gap-3 min-w-0">
          {narrow && (
            <button type="button" className="btn-quiet h-9 w-9 shrink-0 grid place-items-center rounded-lg"
              onClick={() => setRunsOpen(true)} title={t.expandSidebar} aria-label={t.runsTitle}
              aria-controls="runs-drawer" aria-haspopup="dialog" aria-expanded={runsOpen}>
              <PanelLeftOpen className="size-4" />
            </button>
          )}
          <div className="flex items-center gap-2 shrink-0 select-none">
            <img
              src={foxLogo}
              alt="OpenRSE Fox"
              className="h-9 w-9 object-contain shrink-0"
            />
            <img
              src={darkMode ? wordmarkWhite : wordmarkBrown}
              alt="OpenRSE"
              className="hidden min-[550px]:block h-[22px] w-auto object-contain translate-y-[1.5px] shrink-0"
            />
          </div>
          <span
            className="hidden md:inline-block h-4 w-px shrink-0"
            style={{ backgroundColor: 'var(--border-hairline)' }}
          />
          <span className="hidden md:inline-block text-control text-[var(--ink-muted)]">
            {t.workbenchTag}
          </span>
        </div>

        <div className="flex items-center gap-1 sm:gap-2 shrink-0">
          <span className="hidden lg:inline-flex items-center gap-1.5 text-caption mr-2 text-[var(--ink-muted)]">
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ backgroundColor: 'var(--status-success-dot)' }}
            />
            {t.localBadge}
          </span>

          {/* Language Toggle */}
          <button
            type="button"
            onClick={() => setLocale((prev) => (prev === 'en' ? 'zh' : 'en'))}
            title={t.switchLang}
            aria-label={t.switchLang}
            className="btn-quiet h-9 inline-flex items-center gap-1.5 px-2 rounded-lg font-medium"
          >
            <Languages className="w-4 h-4" />
            <span className="hidden min-[440px]:inline">{locale === 'en' ? '中文' : 'EN'}</span>
          </button>

          {/* Theme Toggle */}
          <button
            type="button"
            onClick={() => setDarkMode((v) => !v)}
            title={darkMode ? t.switchToLight : t.switchToDark}
            className="btn-quiet h-9 w-9 inline-flex items-center justify-center rounded-lg"
          >
            {darkMode ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>

          <button
            type="button"
            onClick={() => setCompareOpen(true)}
            aria-controls="compare-runs"
            aria-haspopup="dialog"
            aria-label={t.compare}
            title={t.compare}
            disabled={runs.length < 2}
            className="btn-pill h-9 inline-flex items-center gap-1.5 px-2 sm:px-3 rounded-lg font-medium"
          >
            <GitCompareArrows className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{t.compare}</span>
          </button>

          <button
            type="button"
            onClick={() => setBuilderOpen(true)}
            aria-controls="experiment-builder"
            aria-haspopup="dialog"
            aria-label={t.newRun}
            title={t.newRun}
            className="btn-hot h-9 inline-flex items-center gap-1.5 px-2 sm:px-3.5 rounded-lg font-semibold"
          >
            <Plus className="w-3.5 h-3.5 stroke-[2.5]" />
            <span className="hidden min-[380px]:inline">{t.newRun}</span>
          </button>
        </div>
      </header>

      {/* Error / Notice Banner */}
      {errorBanner && (
        <div
          className="px-5 py-2 border-b flex items-center justify-between gap-3 text-control shrink-0"
          style={{
            backgroundColor: 'var(--status-error-bg)',
            borderColor: 'var(--status-error-border)',
            color: 'var(--status-error-fg)',
          }}
          role="alert"
        >
          <div className="flex items-center gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span className="truncate">{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorBanner('')}
            className="text-caption underline shrink-0 cursor-pointer"
          >
            {t.dismiss}
          </button>
        </div>
      )}

      {/* 3-Pane Workspace */}
      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Pane: Runs Registry */}
        {!narrow && sidebar}
        {!narrow && !sidebarCollapsed && resizeHandle('runs')}

        {/* Center Pane: Main Research Stage (centered architectural max-width prevents giant bloat when sidebars collapse) */}
        <main ref={mainRef} className="flex-1 min-w-0 overflow-y-auto p-3 sm:p-5 lg:p-6 relative">
          {selectedRun && workflowStatus === 'loading' && (
            <div
              className="fixed top-14 left-0 right-0 h-[2px] z-30 pointer-events-none animate-pulse"
              style={{ backgroundColor: 'var(--accent)', opacity: 0.45 }}
            />
          )}
          <div className="max-w-[1220px] mx-auto w-full space-y-5">
          {!snapshot && selectedRun && workflowStatus === 'error' ? (
            <p className="text-body text-[var(--ink-secondary)]" role="status">{t.loadRunError}</p>
          ) : !snapshot && (initialLoading || selectedRun) ? (
            <div className="space-y-4 animate-pulse pt-2" role="status">
              <span className="sr-only">{t.loadingRun}</span>
              <div className="h-7 w-2/3 rounded-lg" style={{ backgroundColor: 'var(--bg-hover)' }} />
              <div className="surface-card h-12 rounded-xl" />
              <div className="surface-card h-[340px] rounded-2xl" />
              <div className="surface-card h-[180px] rounded-2xl" />
            </div>
          ) : !snapshot || !run ? (
            <div className="h-full flex flex-col items-center justify-center text-center py-20 px-6">
              <div
                className="w-12 h-12 rounded-2xl border flex items-center justify-center mb-4"
                style={{
                  backgroundColor: 'var(--bg-surface)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--accent)',
                }}
              >
                <FlaskConical className="w-6 h-6" />
              </div>
              <h2
                className="font-display text-title font-semibold mb-1.5"
                style={{ color: 'var(--ink-primary)' }}
              >
                {t.emptyTitle}
              </h2>
              <p className="text-body max-w-md mb-5" style={{ color: 'var(--ink-muted)' }}>
                {t.emptyDesc}
              </p>
              <button
                type="button"
                onClick={() => setBuilderOpen(true)}
                className="btn-hot inline-flex items-center gap-1.5 px-4 py-2 rounded-[11px] text-body font-semibold cursor-pointer"
              >
                <Plus className="w-4 h-4" />
                {t.configureNew}
              </button>
            </div>
          ) : (
            <>
              <RunOverview
                key={run.id}
                snapshot={snapshot}
                runs={runs}
                locale={locale}
                canAct={canAct}
                nowSec={nowSec}
              />

              {/* Three-phase research workflow */}
              <PipelineStage
                phases={snapshot.phases}
                statuses={snapshot.statuses}
                selectedNode={selectedNode}
                onSelectNode={setSelectedNode}
                rounds={snapshot.rounds}
                currentRound={snapshot.number}
                onSelectRound={(r) => setSelectedRound(r)}
                canStop={canStop}
                onStop={handleStop}
                stopping={stoppingRun === run.id}
                locale={locale}
                darkMode={darkMode}
                roundScore={getRoundScore(snapshot)}
                direction={run.direction}
                baseline={run.baseline}
              />

              {/* Validation Metric Trajectory + Candidate Table (click points to jump rounds!) */}
              <MetricTrajectory
                key={run.id}
                trends={snapshot.trends}
                metric={run.metric}
                direction={run.direction}
                baseline={run.baseline}
                champion={run.champion}
                currentRound={snapshot.number}
                onSelectRound={(r) => setSelectedRound(r)}
                locale={locale}
              />

              {/* Compact-screen Inspector fallback (< xl) */}
              <div
                className="xl:hidden rounded-2xl border overflow-hidden"
                style={{ borderColor: 'var(--border-hairline)' }}
              >
                <StepInspector
                  snapshot={snapshot}
                  activeTab={inspectorTab}
                  onTabChange={setInspectorTab}
                  onPreviewArtifact={handlePreviewArtifact}
                  locale={locale}
                />
              </div>
            </>
          )}
          </div>
        </main>

        {/* Resizable Drag Handle + Collapsible Right Pane: Step Inspector */}
        {!snapshot && selectedRun && (
          <div
            aria-hidden="true"
            className="glass-rail hidden xl:block h-full shrink-0 border-l border-[var(--border-hairline)]"
            style={{ width: inspectorCollapsed ? '48px' : widths.inspector }}
          />
        )}
        {snapshot && (
          <>
            {!inspectorCollapsed && resizeHandle('inspector')}

            <div
              className={`hidden xl:block h-full shrink-0 ${
                dragging === 'inspector' ? '' : 'transition-[width] duration-200'
              }`}
              style={{ width: inspectorCollapsed ? '48px' : `${widths.inspector}px` }}
            >
              <StepInspector
                snapshot={snapshot}
                activeTab={inspectorTab}
                onTabChange={setInspectorTab}
                onPreviewArtifact={handlePreviewArtifact}
                locale={locale}
                collapsed={inspectorCollapsed}
                onToggleCollapse={() => setInspectorCollapsed((c) => !c)}
              />
            </div>
          </>
        )}
      </div>

      {/* Drawers & Modals */}
      {narrow && runsOpen && (
        <WorkbenchDialog id="runs-drawer" title={t.runsTitle} locale={locale}
          onClose={() => setRunsOpen(false)} ownHeader>
          {sidebar}
        </WorkbenchDialog>
      )}
      {builderOpen && (
        <ExperimentBuilder
          onClose={() => setBuilderOpen(false)}
          onStarted={(runId) => {
            handleSelectRun(runId)
            refreshRuns()
          }}
          locale={locale}
        />
      )}

      {compareOpen && (
        <CompareModal
          runs={runs}
          initialA={selectedRun}
          onClose={() => setCompareOpen(false)}
          locale={locale}
        />
      )}

      <ArtifactModal
        open={artifactState.open}
        filePath={artifactState.filePath}
        content={artifactState.content}
        partial={artifactState.partial}
        loading={artifactState.loading}
        error={artifactState.error}
        onClose={closeArtifact}
        locale={locale}
      />
    </div>
  )
}
