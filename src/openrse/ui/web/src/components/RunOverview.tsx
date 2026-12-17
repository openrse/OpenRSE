import { useEffect, useState } from 'react'
import {
  Check, ChevronDown, Clock3, Copy, Cpu,
  FlaskConical, MessagesSquare, Shield,
} from 'lucide-react'
import type { RunSummary, WorkflowSnapshot } from '../types'
import { formatDuration } from '../lib/constants'
import { STEP_I18N, UI_TEXT, formatProtocolShort, type Locale } from '../lib/i18n'
import { StatusPill } from './StatusPill'

const LOCAL_CLOCK = new Intl.DateTimeFormat('en-GB', {
  hour: '2-digit',
  minute: '2-digit',
  second: '2-digit',
  hourCycle: 'h23',
})

function RunStats({ snapshot, locale, nowSec }: {
  snapshot: WorkflowSnapshot
  locale: Locale
  nowSec: number
}) {
  const { run, timing } = snapshot
  const t = UI_TEXT[locale]
  const evaluatedCount =
    run.summary?.candidate_experiments?.evaluated ??
    snapshot.trends.filter((tr) => tr.kind === 'formal' && tr.status === 'success').length
  const plannedCount =
    run.summary?.candidate_experiments?.planned ?? run.planned_rounds ?? 0

  const elapsedEnd =
    timing?.ended_at ?? (run.status === 'running' ? nowSec : null)
  const runElapsed =
    typeof timing?.started_at === 'number' && typeof elapsedEnd === 'number'
      ? formatDuration(elapsedEnd - timing.started_at)
      : '—'

  return (
    <dl className="overview-stats">
      <div title={`${t.modelCalls} · ${(run.budget?.tokens || 0).toLocaleString()} tokens`}>
        <dt><MessagesSquare aria-hidden="true" /><span className="sr-only">{t.modelCalls}</span></dt>
        <dd>{(run.budget?.calls || 0).toLocaleString()} <span>{t.callsShort}</span></dd>
      </div>
      <div title={t.evaluations}>
        <dt><FlaskConical aria-hidden="true" /><span className="sr-only">{t.evaluations}</span></dt>
        <dd>{evaluatedCount}/{plannedCount} <span>{t.evalsShort}</span></dd>
      </div>
      <div title={`${t.localTime} ${LOCAL_CLOCK.format(nowSec * 1000)}`}>
        <dt><Clock3 aria-hidden="true" /><span className="sr-only">{t.elapsed}</span></dt>
        <dd>{runElapsed}</dd>
      </div>
    </dl>
  )
}

const runLeaf = (id: string) => id.split(/[\\/]/).filter(Boolean).at(-1) || id

export function RunOverview({ snapshot, runs, locale, canAct, nowSec }: {
  snapshot: WorkflowSnapshot
  runs: RunSummary[]
  locale: Locale
  canAct: boolean
  nowSec: number
}) {
  const { run, timing } = snapshot
  const stepLabels = STEP_I18N[locale]
  const t = UI_TEXT[locale]
  const [copied, setCopied] = useState<'ok' | 'failed' | null>(null)
  const name = runLeaf(run.id)
  const duplicate = runs.some(other => other.id !== run.id && other.task === run.task && runLeaf(other.id) === name)
  const goal = run.goal?.trim()
  const protocol = run.protocol
  const model = run.model?.replace(/^[^/]+\//, '')
  useEffect(() => {
    if (!copied) return
    const timeout = window.setTimeout(() => setCopied(null), 1800)
    return () => window.clearTimeout(timeout)
  }, [copied])

  const copyProtocol = async () => {
    if (!canAct || !protocol) return
    try {
      await navigator.clipboard.writeText(protocol)
      setCopied('ok')
    } catch {
      setCopied('failed')
    }
  }

  return (
    <section className="run-overview text-caption tabular-nums" aria-label={t.runEyebrow}>
      <div className="run-identity">
        <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
          <div className="flex min-w-0 flex-1 items-baseline gap-2 text-control font-medium">
            <span className="text-[var(--rust)]">{run.task}</span>
            {goal && (
              <>
                <span aria-hidden="true" className="text-[var(--ink-muted)]">/</span>
                <span className="min-w-0 font-semibold" title={run.id}>
                  {duplicate && <span className="font-normal text-[var(--ink-muted)]">{run.id.slice(0, -name.length)}</span>}
                  {name}
                </span>
              </>
            )}
          </div>
          <StatusPill status={run.status} locale={locale} />
        </div>
        <h1 className="mt-1 text-title leading-snug tracking-tight font-semibold">
          {goal || (duplicate ? run.id : name)}
        </h1>
        <div className="overview-meta mt-1.5 flex flex-wrap items-baseline gap-x-5 gap-y-2 text-[var(--ink-muted)]">
          <details className="group min-w-0 flex-auto">
            <summary className="flex flex-wrap items-center gap-x-4 gap-y-1 cursor-pointer rounded-sm list-none">
              {model && (
                <span className="inline-flex min-w-0 items-center gap-1.5" title={run.model}>
                  <Cpu className="size-3.5 shrink-0" aria-hidden="true" />
                  {model}
                </span>
              )}
              {protocol && (
                <span className="inline-flex min-w-0 items-center gap-1.5" title={protocol}>
                  <Shield className="size-3.5 shrink-0" aria-hidden="true" />
                  <span className="truncate max-w-[26ch]">{formatProtocolShort(protocol)}</span>
                </span>
              )}
              {run.mode === 'baseline_only' && <span>{t.baselineOnly}</span>}
              <span className="inline-flex items-center gap-1 font-medium text-[var(--ink-secondary)] group-hover:text-[var(--rust)] group-active:underline">
                {t.runDetails}
                <ChevronDown className="size-3.5 group-open:rotate-180" aria-hidden="true" />
              </span>
            </summary>
            <dl className="mt-2 grid grid-cols-[auto_minmax(0,1fr)] gap-x-4 gap-y-1">
              <dt>{t.runId}</dt>
              <dd>{run.id}</dd>
              {run.model && <><dt>{t.dimModel}</dt><dd>{run.model}</dd></>}
              {protocol && (
                <>
                  <dt>{t.protocolTag}</dt>
                  <dd>
                    <button
                      type="button"
                      disabled={!canAct}
                      onClick={copyProtocol}
                      title={`${t.copy} · ${protocol}`}
                      aria-label={`${t.copy} · ${t.protocolTag}`}
                      className="inline-flex max-w-full items-start gap-1.5 text-left hover:text-[var(--rust)] active:underline"
                    >
                      {copied === 'ok' ? <Check className="mt-0.5 size-3.5 shrink-0" /> : <Copy className="mt-0.5 size-3.5 shrink-0" />}
                      <span>{protocol}</span>
                    </button>
                    <span role="status" className="block">{copied === 'ok' ? t.copiedProtocol : copied === 'failed' ? t.copyFailed : ''}</span>
                  </dd>
                </>
              )}
            </dl>
          </details>
          <RunStats snapshot={snapshot} locale={locale} nowSec={nowSec} />
        </div>
      </div>
      {(timing?.step || timing?.training) && (
        <div className="mt-2 flex flex-wrap items-center gap-2 text-[var(--status-running-fg)]">
          {timing.step && (
            <>
              <span className="w-1.5 h-1.5 rounded-full dot-running bg-[var(--status-running-dot)]" />
              {stepLabels[timing.step.name] || timing.step.name}
              <span className="font-mono-num">{formatDuration(nowSec - timing.step.started_at)}</span>
            </>
          )}
          {timing.training && (
            <span className="font-mono-num">
              {typeof timing.training.max_epochs === 'number'
                ? `${timing.training.completed_epochs}/${timing.training.max_epochs} ep`
                : `${timing.training.completed_epochs} ep`}
            </span>
          )}
        </div>
      )}
    </section>
  )
}
