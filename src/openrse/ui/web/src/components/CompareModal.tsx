import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { ArrowLeftRight, AlertTriangle, CheckCircle2, LoaderCircle } from 'lucide-react'
import type { CompareResponse, RunSummary, TrendPoint } from '../types'
import { api } from '../lib/api'
import { formatDelta, formatMetric } from '../lib/constants'
import { UI_TEXT, formatProtocolShort, metricLabel, type Locale } from '../lib/i18n'
import { ComparisonPlot } from './ComparisonPlot'
import { StatusPill } from './StatusPill'
import { WorkbenchDialog } from './WorkbenchDialog'

interface CompareModalProps {
  runs: RunSummary[]
  initialA: string
  onClose: () => void
  locale: Locale
}

function matches(a: RunSummary, b: RunSummary) {
  return !!a.protocol && !!a.metric && ['min', 'max'].includes(a.direction)
    && a.protocol === b.protocol && a.metric === b.metric && a.direction === b.direction
}

function defaultPair(runs: RunSummary[], initial: string) {
  const a = runs.find(r => r.id === initial) || runs[0]
  const others = runs.filter(r => r.id !== a?.id)
  const b = others.find(r => matches(a, r) && r.task === a.task)
    || others.find(r => matches(a, r)) || others[0]
  return { a: a?.id || '', b: b?.id || '' }
}

function optionName(run: RunSummary) {
  const parts = run.id.split(/[\\/]/)
  const leaf = parts.pop()
  return [leaf, run.task, parts.join('/')].filter(Boolean).join(' · ')
}

// Protocols often share the readable prefix and differ only in a later hash.
function protocolLabel(id: string, other?: string) {
  const label = formatProtocolShort(id)
  if (!other || id === other || label !== formatProtocolShort(other)) return label
  const parts = id.split('/')
  const peers = other.split('/')
  const index = parts.findIndex((part, i) => part !== peers[i])
  if (index < 0) return label
  const part = parts[index]
  const peer = peers[index] || ''
  let start = 0
  while (start < part.length && part[start] === peer[start]) start++
  const from = start < 16 ? 0 : start - 3
  const end = from + 18
  return `${label} · ${from ? '…' : ''}${part.slice(from, end)}${part.length > end ? '…' : ''}`
}

function deltaLabel(delta: ReturnType<typeof formatDelta>) {
  if (!delta) return '—'
  const tone = delta.neutral ? 'var(--ink-muted)' :
    delta.positive ? 'var(--status-success-fg)' : 'var(--status-error-fg)'
  return <span className="font-mono-num" style={{ color: tone }}>{delta.text}</span>
}

type ComparisonData = CompareResponse & { trends?: TrendPoint[][] | null }

function ComparisonDetails({ result, locale }: { result: ComparisonData; locale: Locale }) {
  const t = UI_TEXT[locale]
  const [a, b] = result.runs
  const comparable = result.comparable && matches(a, b)
  const diff = comparable && formatDelta(b.champion, a.champion, a.direction)
  const fields = ['protocol', 'metric', 'direction'] as const
  const different = fields.some(key => a[key] !== b[key])
  const direction = (run: RunSummary) =>
    run.direction === 'min' ? t.lowerBetter : run.direction === 'max' ? t.higherBetter : '—'

  const row = (label: string, render: (r: RunSummary) => ReactNode, highlight = false) => (
    <tr className={highlight ? 'mismatch' : undefined}>
      <th scope="row">{label}</th>
      <td>{render(a)}</td>
      <td>{render(b)}</td>
    </tr>
  )
  return (
    <>
      <div role="status" className="comparison-verdict">
        {comparable ? (
          <>
            <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <span className="inline-flex items-center gap-1.5 text-[var(--status-success-fg)]">
                <CheckCircle2 className="size-4 shrink-0" />{t.comparableYes}
              </span>
              <span>{metricLabel(a.metric)} · {direction(a)}</span>
            </span>
            {diff && <span>{t.compareDiff} (B − A) <strong>{deltaLabel(diff)}</strong></span>}
          </>
        ) : (
          <span className="flex items-center gap-2 text-[var(--status-running-fg)]">
            <AlertTriangle className="size-4 shrink-0" />{different ? t.comparableNo : t.unverifiedPair}
          </span>
        )}
      </div>
      <table className="comparison-table">
        <thead>
          <tr>
            <th scope="col">{t.dimCol}</th>
            <th scope="col">{t.studyA}</th>
            <th scope="col">{t.studyB}</th>
          </tr>
        </thead>
        {!comparable && (
          <tbody>
            {row(t.dimMetric, r => metricLabel(r.metric) || '—', a.metric !== b.metric)}
            {row(t.dimDirection, direction, a.direction !== b.direction)}
          </tbody>
        )}
        <tbody className="comparison-scores">
          {row(t.dimBest, r => <strong>{formatMetric(r.champion)}</strong>)}
          {row(t.dimBaseline, r => <span>{formatMetric(r.baseline)}</span>)}
          {row(t.colDelta, r => <span>{deltaLabel(formatDelta(r.champion, r.baseline, r.direction))}</span>)}
        </tbody>
        <tbody>
          {row(t.dimTaskStatus, r => (
            <div className="flex flex-wrap gap-x-2 gap-y-1 items-center">
              {r.task} <StatusPill status={r.status} compact locale={locale} />
            </div>
          ))}
          {comparable && result.trends && (
            <tr><td colSpan={3} className="plot-cell"><ComparisonPlot trends={result.trends} run={a} locale={locale} /></td></tr>
          )}
          {row(t.dimProtocol, r => r.protocol ? (
            <details className="text-caption">
              <summary className="cursor-pointer" title={r.protocol}>
                {protocolLabel(r.protocol, r === a ? b.protocol : a.protocol)}
              </summary>
              <code className="block mt-1">{r.protocol}</code>
            </details>
          ) : t.unverified, a.protocol !== b.protocol)}
          {row(t.dimModel, r => <span title={r.model}>{r.model?.replace(/^[^/]+\//, '') || '—'}</span>)}
          {row(t.dimCalls, r => (
            <span className="tabular-nums">
              {r.budget?.calls?.toLocaleString() ?? '—'}
              {r.budget?.tokens != null && <span className="dialog-hint"> · {r.budget.tokens.toLocaleString()} tokens</span>}
            </span>
          ))}
          {row(t.dimRunId, r => <code className="text-caption">{r.id}</code>)}
        </tbody>
      </table>
    </>
  )
}

// The selection key remounts this panel on pair changes, never on background list refreshes.
function Comparison({ a, b, revision, locale }: { a: string; b: string; revision: string; locale: Locale }) {
  const [result, setResult] = useState<ComparisonData | null>(null)
  const [error, setError] = useState('')
  const [pending, setPending] = useState(true)
  const [request, setRequest] = useState({ revision })
  const t = UI_TEXT[locale]

  // Coalesce updates from /api/runs so a slow comparison can finish even during a busy run.
  useEffect(() => {
    if (!pending && request.revision !== revision) setRequest({ revision })
  }, [pending, request, revision])

  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller
    setPending(true)
    async function load() {
      let pair: CompareResponse | undefined
      try {
        pair = await api.compare(a, b)
        if (signal.aborted) return
        if (pair.comparable && matches(pair.runs[0], pair.runs[1])) {
          const snapshots = await Promise.all([a, b].map(id => api.workflow(id, 'resolve_scope', null, signal)))
          if (signal.aborted) return
          // Take each score and its measurements from the same workflow read.
          setResult({ comparable: true, runs: snapshots.map(s => s.run), trends: snapshots.map(s => s.trends) })
        } else {
          setResult(pair)
        }
        setError('')
      } catch (err) {
        if (signal.aborted) return
        const summary = pair
        if (summary) setResult(previous => previous ?? { ...summary, trends: null })
        setError(err instanceof Error ? err.message : String(err))
      } finally {
        if (!signal.aborted) setPending(false)
      }
    }
    void load()
    return () => controller.abort()
  }, [a, b, request])

  if (!result && !error) return (
    <div role="status" className="dialog-placeholder">
      <LoaderCircle className="size-4 motion-safe:animate-spin" />{t.comparing}
    </div>
  )
  return (
    <>
      {error && (
        <div role="alert" className={result ? 'flex items-center gap-2 mb-2 dialog-hint' : 'dialog-placeholder flex-col'}>
          <span className="text-[var(--status-error-fg)]">
            {!result ? error : result.trends === null ? t.errorTrends : t.compareRefreshFailed}
          </span>
          <button className="btn-pill px-3 py-1 rounded-lg" disabled={pending} onClick={() => setRequest({ revision })}>
            {pending ? t.comparing : t.retry}
          </button>
        </div>
      )}
      {result && <ComparisonDetails result={result} locale={locale} />}
    </>
  )
}

export function CompareModal({ runs, initialA, onClose, locale }: CompareModalProps) {
  const t = UI_TEXT[locale]
  const [selection, setSelection] = useState(() => defaultPair(runs, initialA))
  const { a, b } = selection
  const groups = useMemo(() => {
    const byTask = new Map<string, RunSummary[]>()
    for (const run of runs) {
      if (!byTask.has(run.task)) byTask.set(run.task, [])
      byTask.get(run.task)!.push(run)
    }
    return [...byTask.entries()]
  }, [runs])
  const runA = runs.find(r => r.id === a)
  const runB = runs.find(r => r.id === b)
  const valid = a !== b && !!runA && !!runB
  const revision = JSON.stringify([runA, runB].map(r => r && [
    r.updated_at, r.status, r.champion, r.baseline, r.budget?.calls, r.budget?.tokens, r.protocol, r.metric, r.direction,
  ]))
  useEffect(() => {
    if (!valid && runs.length >= 2) setSelection(defaultPair(runs, a))
  }, [a, runs, valid])

  const picker = (side: 'a' | 'b') => (
    <label className="min-w-0">
      <span className="dialog-label">
        <span aria-hidden="true" className={`series-key series-${side}`} />
        {side === 'a' ? t.studyA : t.studyB}
      </span>
      <select id={`compare-${side}`} className="dialog-input" value={selection[side]} title={selection[side]}
        onChange={event => setSelection({ ...selection, [side]: event.target.value })}>
        {groups.map(([task, items]) => (
          <optgroup label={task} key={task}>
            {items.map(run => (
              <option key={run.id} value={run.id} disabled={run.id === (side === 'a' ? b : a)}>
                {optionName(run)}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </label>
  )
  return (
    <WorkbenchDialog id="compare-runs" title={t.compareTitle} locale={locale} onClose={onClose}>
      {valid ? (
        <>
          <div className="compare-selection">
            {picker('a')}
            <button type="button" id="swap-runs" className="btn-quiet rounded-lg p-2.5"
              aria-label={t.swapRuns} title={t.swapRuns} onClick={() => setSelection({ a: b, b: a })}>
              <ArrowLeftRight className="size-4" />
            </button>
            {picker('b')}
          </div>
          <div key={JSON.stringify([a, b])} className="dialog-content">
            <Comparison a={a} b={b} revision={revision} locale={locale} />
          </div>
        </>
      ) : <p role="status" className="dialog-placeholder">{t.needTwo}</p>}
    </WorkbenchDialog>
  )
}
