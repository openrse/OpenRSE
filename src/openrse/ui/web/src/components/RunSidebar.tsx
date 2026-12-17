import { useEffect, useMemo, useState } from 'react'
import {
  Search,
  PanelLeftClose,
  PanelLeftOpen,
  ChevronDown,
  ChevronRight,
  FolderKanban,
  List,
} from 'lucide-react'
import type { RunSummary } from '../types'
import { formatDelta, formatMetric } from '../lib/constants'
import { STATUS_I18N, UI_TEXT, type Locale } from '../lib/i18n'
import { getStatusTone } from './StatusPill'

interface RunSidebarProps {
  runs: RunSummary[]
  selectedRunId: string
  onSelectRun: (runId: string) => void
  collapsed: boolean
  width: number | '100%'
  onToggleCollapse: () => void
  onNewExperiment: () => void
  locale: Locale
}

type FilterKey = 'all' | 'running' | 'completed' | 'issue'
type GroupMode = 'grouped' | 'flat'

const pathParts = (id: string) => id.split(/[\\/]/).filter(Boolean)

export function RunSidebar({
  runs,
  selectedRunId,
  onSelectRun,
  collapsed,
  width,
  onToggleCollapse,
  onNewExperiment,
  locale,
}: RunSidebarProps) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<FilterKey>('all')
  const [groupMode, setGroupMode] = useState<GroupMode>('grouped')
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({})
  const t = UI_TEXT[locale]

  // Keep duplicate names distinguishable even when a filter hides one of them.
  const repeatedNames = useMemo(() => {
    const seen = new Set<string>()
    const repeated = new Set<string>()
    for (const run of runs) {
      const name = pathParts(run.id).at(-1) || run.id
      if (seen.has(name)) repeated.add(name)
      seen.add(name)
    }
    return repeated
  }, [runs])

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase()
    return runs.filter((r) => {
      if (filter === 'running' && !['running', 'queued'].includes(r.status)) return false
      if (filter === 'completed' && !['completed', 'success'].includes(r.status)) return false
      if (filter === 'issue' && !['failed', 'interrupted', 'stopped'].includes(r.status)) return false
      if (!q) return true
      return (
        r.id.toLowerCase().includes(q) ||
        r.task.toLowerCase().includes(q) ||
        (r.goal || '').toLowerCase().includes(q) ||
        (r.model || '').toLowerCase().includes(q)
      )
    })
  }, [runs, query, filter])

  // Group by task while preserving reverse-chronological order (most recent task & most recent run first)
  const taskGroups = useMemo(() => {
    const map = new Map<string, RunSummary[]>()
    for (const r of filteredRuns) {
      const key = r.task || 'other'
      const arr = map.get(key)
      if (arr) arr.push(r)
      else map.set(key, [r])
    }
    return Array.from(map.entries()).map(([task, items]) => ({
      task,
      items,
    }))
  }, [filteredRuns])

  // Ensure the group containing the currently selected run stays expanded
  useEffect(() => {
    const selected = runs.find((r) => r.id === selectedRunId)
    if (!selected) return
    setCollapsedGroups((prev) =>
      prev[selected.task] ? { ...prev, [selected.task]: false } : prev,
    )
  }, [selectedRunId, runs])

  const toggleGroup = (task: string) => {
    setCollapsedGroups((prev) => ({ ...prev, [task]: !prev[task] }))
  }

  const renderRunRow = (item: RunSummary, hideTaskTitle = false) => {
    const selected = item.id === selectedRunId
    const delta = formatDelta(item.champion, item.baseline, item.direction)
    const tone = getStatusTone(item.status)
    const statusText = STATUS_I18N[locale][item.status] || item.status
    const parts = pathParts(item.id)
    const name = parts.at(-1) || item.id
    // Keep variants like _cap48 and _cap12 distinct when the sidebar narrows.
    const suffix = name.match(/[-_][a-zA-Z0-9]{0,7}\d$/)?.[0] ?? ''
    const parent = repeatedNames.has(name) && parts.at(-2)

    return (
      <button
        key={item.id}
        type="button"
        onClick={() => onSelectRun(item.id)}
        title={`${item.task} · ${item.id}\n${item.goal || ''}`}
        aria-current={selected ? 'true' : undefined}
        className="run-entry grid w-full grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-1.5 gap-y-1 rounded-md px-2 py-2 text-left text-caption"
      >
        <span className="flex min-w-0 items-baseline gap-1">
          <span className="flex min-w-0 text-control font-medium leading-snug">
            <span className="truncate">{name.slice(0, name.length - suffix.length)}</span>
            {suffix && <span className="shrink-0">{suffix}</span>}
          </span>
          {parent && <span className="flex-1 truncate text-[var(--ink-muted)]">· {parent}</span>}
        </span>
        <span className="font-mono-num text-right font-medium">{formatMetric(item.champion)}</span>
        <span className="col-span-2 flex min-w-0 items-center gap-1.5 text-[var(--ink-muted)]">
          <span
            className={`h-1.5 w-1.5 rounded-full shrink-0 ${tone.running ? 'dot-running' : ''}`}
            style={{ backgroundColor: tone.dot }}
          />
          <span className="truncate">{statusText}{!hideTaskTitle && ` · ${item.task}`}</span>
          {delta && (item.champion === item.baseline ? (
            <span className="ml-auto shrink-0" title={`${t.colDelta} ${delta.text}`}>{t.atBaseline}</span>
          ) : (
            <span className="ml-auto shrink-0 font-mono-num text-right" style={{
              color: delta.neutral ? 'var(--ink-muted)' : delta.positive ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
            }}>
              {delta.text}
            </span>
          ))}
        </span>
      </button>
    )
  }

  if (collapsed) {
    return (
      <aside
        className="glass-rail w-12 shrink-0 flex flex-col items-center py-3 gap-3 border-r select-none"
        style={{
          borderColor: 'var(--border-hairline)',
        }}
      >
        <button
          type="button"
          onClick={onToggleCollapse}
          title={t.expandSidebar}
          className="btn-quiet p-2 rounded-lg"
        >
          <PanelLeftOpen className="w-4 h-4" />
        </button>
        <div
          className="text-caption font-mono-num font-semibold px-1.5 py-0.5 rounded"
          style={{ backgroundColor: 'var(--bg-hover)', color: 'var(--ink-secondary)' }}
        >
          {runs.length}
        </div>
      </aside>
    )
  }

  return (
    <aside
      className="glass-rail shrink-0 flex flex-col border-r h-full overflow-hidden"
      style={{
        width,
        borderColor: 'var(--border-hairline)',
      }}
    >
      {/* Sidebar header */}
      <div
        className="px-2.5 pt-3 pb-2.5 border-b flex flex-col gap-2 shrink-0"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex items-center justify-between gap-1">
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className="text-control font-semibold truncate"
              style={{ color: 'var(--ink-secondary)' }}
            >
              {t.runsTitle}
            </span>
            <span
              className="text-caption font-mono-num px-1.5 py-0.5 rounded-md font-medium shrink-0"
              style={{
                backgroundColor: 'var(--bg-hover)',
                color: 'var(--ink-muted)',
              }}
            >
              {filteredRuns.length}
            </span>
          </div>

          <div className="flex items-center gap-0.5 shrink-0">
            <button
              type="button"
              onClick={() => setGroupMode((m) => (m === 'grouped' ? 'flat' : 'grouped'))}
              title={
                groupMode === 'grouped'
                  ? locale === 'en'
                    ? 'Switch to chronological list'
                    : '切换为时间倒序平铺'
                  : locale === 'en'
                    ? 'Group by task'
                    : '按任务分组折叠'
              }
              className="btn-quiet p-1 rounded-md"
              style={{ color: groupMode === 'grouped' ? 'var(--accent)' : 'var(--ink-muted)' }}
            >
              {groupMode === 'grouped' ? (
                <FolderKanban className="w-3.5 h-3.5" />
              ) : (
                <List className="w-3.5 h-3.5" />
              )}
            </button>
            <button
              type="button"
              onClick={onToggleCollapse}
              title={t.collapseSidebar}
              className="btn-quiet p-1 rounded-md"
              style={{ color: 'var(--ink-muted)' }}
            >
              <PanelLeftClose className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Search input */}
        <div className="relative">
          <Search
            className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
            style={{ color: 'var(--ink-muted)' }}
          />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder={t.searchPlaceholder}
            aria-label={t.searchPlaceholder}
            className="run-search w-full pl-8 pr-2.5 py-1.5 text-caption rounded-lg border"
            style={{
              backgroundColor: 'var(--bg-surface)',
              borderColor: 'var(--border-control)',
              color: 'var(--ink-primary)',
            }}
          />
        </div>

        {/* Filter pills */}
        <div className="flex flex-wrap items-center justify-between gap-0.5">
          {(
            [
              ['all', t.filterAll],
              ['running', t.filterRunning],
              ['completed', t.filterDone],
              ['issue', t.filterIssue],
            ] as [FilterKey, string][]
          ).map(([key, label]) => {
            const active = filter === key
            return (
              <button
                key={key}
                type="button"
                onClick={() => setFilter(key)}
                aria-pressed={active}
                className="btn-quiet px-1 py-0.5 rounded-md font-medium"
              >
                {label}
              </button>
            )
          })}
        </div>
      </div>

      {/* Runs list (Grouped by Task OR Flat Reverse-Chronological) */}
      <div className="flex-1 min-h-0 overflow-y-auto p-2 space-y-1.5">
        {filteredRuns.length === 0 ? (
          <div className="py-10 px-3 text-center">
            <p className="text-caption mb-3" style={{ color: 'var(--ink-muted)' }}>
              {runs.length === 0 ? t.noRuns : t.noMatches}
            </p>
            {runs.length === 0 && (
              <button
                type="button"
                onClick={onNewExperiment}
                className="btn-pill px-3 py-1.5 rounded-lg font-medium"
              >
                {t.createFirstRun}
              </button>
            )}
          </div>
        ) : groupMode === 'flat' ? (
          filteredRuns.map((item) => renderRunRow(item, false))
        ) : (
          taskGroups.map(({ task, items }) => {
            const isCollapsed = !!collapsedGroups[task]
            return (
              <div key={task} className="space-y-1">
                <button
                  type="button"
                  onClick={() => toggleGroup(task)}
                  className="btn-quiet w-full px-1.5 py-1 flex items-center justify-between gap-1.5 rounded-md text-left"
                  aria-expanded={!isCollapsed}
                >
                  <div className="flex items-center gap-1 min-w-0">
                    {isCollapsed ? (
                      <ChevronRight className="w-3 h-3 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                    ) : (
                      <ChevronDown className="w-3 h-3 shrink-0" style={{ color: 'var(--ink-muted)' }} />
                    )}
                    <span
                      className="text-control font-semibold truncate"
                      style={{ color: 'var(--ink-secondary)' }}
                    >
                      {task}
                    </span>
                  </div>
                  <span
                    className="text-caption font-mono-num px-1.5 py-0.5 rounded shrink-0"
                    style={{
                      backgroundColor: 'var(--bg-hover)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    {items.length}
                  </span>
                </button>
                {!isCollapsed && (
                  <div className="space-y-0.5">
                    {items.map((item) => renderRunRow(item, true))}
                  </div>
                )}
              </div>
            )
          })
        )}
      </div>

      {/* Clean non-clipping footer */}
      <div
        className="px-3 py-2.5 border-t text-caption flex items-center justify-between shrink-0"
        style={{
          borderColor: 'var(--border-hairline)',
          color: 'var(--ink-muted)',
        }}
      >
        <span>{t.sqliteLive}</span>
        <span className="font-mono-num">3s</span>
      </div>
    </aside>
  )
}
