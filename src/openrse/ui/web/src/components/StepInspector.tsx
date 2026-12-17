import { useEffect, useMemo, useState } from 'react'
import {
  FileText,
  Copy,
  Check,
  CheckCircle2,
  XCircle,
  ChevronDown,
  ChevronRight,
  Activity,
  Clock,
  Search,
  Sparkles,
  PanelRightClose,
  PanelRightOpen,
} from 'lucide-react'
import type { WorkflowEvent, WorkflowSnapshot } from '../types'
import {
  formatDelta,
  formatMetric,
  formatHumanDuration,
  formatSmartNumber,
  formatTimestamp,
} from '../lib/constants'
import {
  FIELD_I18N,
  METHOD_I18N,
  STATUS_I18N,
  STEP_I18N,
  UI_TEXT,
  formatProtocolShort,
  metricLabel,
  type Locale,
} from '../lib/i18n'
import { isPlainObject, isEmptyValue, stepOutputSections } from '../lib/stepOutput'
import { StatusPill } from './StatusPill'

type InspectorTab = 'output' | 'input' | 'events' | 'checkpoint' | 'artifacts'
type ArtifactFilter = 'all' | 'logs' | 'code' | 'data'

interface StepInspectorProps {
  snapshot: WorkflowSnapshot
  activeTab: InspectorTab
  onTabChange: (tab: InspectorTab) => void
  onPreviewArtifact: (path: string) => void
  locale: Locale
  collapsed?: boolean
  onToggleCollapse?: () => void
}

function humanizeKey(key: string, locale: Locale): string {
  const dict = FIELD_I18N[locale]
  if (dict[key]) return dict[key]
  const metric = metricLabel(key)
  if (metric !== key) return metric
  return key
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

function humanizeToken(raw: string): string {
  return raw
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

function isHexOrProtocolString(value: string, fieldKey?: string): boolean {
  if (fieldKey && /protocol|sha256|digest|hash/i.test(fieldKey) && value.length > 40) {
    return true
  }
  return value.length > 72 && /[0-9a-f]{32,}/i.test(value)
}

function countItems(v: unknown): number | null {
  if (Array.isArray(v)) return v.length
  if (isPlainObject(v)) return Object.keys(v).filter((k) => !isEmptyValue(v[k])).length
  return null
}

const words = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter(undefined, { granularity: 'word' }) : null

// Prefer a paragraph ending near the limit. A word segment also works for unspaced Chinese.
function prosePreview(text: string, limit: number) {
  if (text.length <= limit) return text
  const head = text.slice(0, limit)
  const lineBreak = head.lastIndexOf('\n')
  if (lineBreak >= limit * 0.65) return head.slice(0, lineBreak).trimEnd()
  const boundary = words?.segment(text).containing(limit)?.index ?? head.lastIndexOf(' ')
  return (boundary > 0 ? head.slice(0, boundary) : head).trimEnd()
}

function ProseText({ text, limit = 300, locale }: { text: string; limit?: number; locale: Locale }) {
  const [expanded, setExpanded] = useState(false)
  const t = UI_TEXT[locale]
  const preview = useMemo(() => prosePreview(text, limit), [text, limit])
  const canExpand = preview !== text
  return (
    <div>
      <p
        className="text-control leading-[1.55] whitespace-pre-wrap [overflow-wrap:anywhere]"
        style={{ color: 'var(--ink-primary)' }}
      >
        {canExpand && !expanded ? `${preview}…` : text}
      </p>
      {canExpand && (
        <button
          type="button"
          aria-expanded={expanded}
          onClick={() => setExpanded((v) => !v)}
          className="mt-1 text-caption font-medium text-[var(--rust)] hover:underline active:underline"
        >
          {expanded ? t.collapseText : t.expandText(text.length)}
        </button>
      )}
    </div>
  )
}

/**
 * Compact disclosure drawer (no heavy outer box-inside-box borders)
 */
function InlineDisclosure({
  label,
  badge,
  defaultOpen = false,
  children,
}: {
  label: string
  badge?: string | number | null
  defaultOpen?: boolean
  children: React.ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <div>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="btn-quiet inline-flex max-w-full items-center gap-1.5 text-left font-medium py-1 px-1.5 -ml-1.5 rounded-md"
        style={{ color: open ? 'var(--accent)' : 'var(--ink-secondary)' }}
      >
        {open ? <ChevronDown className="w-3.5 h-3.5 shrink-0" /> : <ChevronRight className="w-3.5 h-3.5 shrink-0" />}
        <span className="[overflow-wrap:anywhere]">{label}</span>
        {badge !== undefined && badge !== null && (
          <span
            className="text-caption font-mono-num px-1.5 rounded-full"
            style={{
              backgroundColor: 'var(--bg-hover)',
              color: 'var(--ink-muted)',
            }}
          >
            {badge}
          </span>
        )}
      </button>
      {open && (
        <div
          className="mt-1 pl-2.5 border-l space-y-2 animate-fade-in"
          style={{ borderColor: 'var(--border-strong)' }}
        >
          {children}
        </div>
      )}
    </div>
  )
}

// A plan can list instructions. Only completed observations carry a check outcome.
function CheckMatrix({ items, locale }: { items: unknown[]; locale: Locale }) {
  const t = UI_TEXT[locale]
  return (
    <div className="space-y-3">
      {items.map((item, idx) => {
        if (!isPlainObject(item)) return <EditorialValue key={idx} value={item} depth={2} locale={locale} />
        const values = isPlainObject(item.values) ? item.values : {}
        const status = values.status ?? item.status
        const passed = values.passed ?? item.passed
        const unavailable = status === 'unavailable' || status === 'error'
        const failed = passed === false || status === 'failed'
        const verified = passed === true || status === 'passed' || status === 'success'
        const Icon = unavailable ? Activity : failed ? XCircle : verified ? CheckCircle2 : Activity
        const color = unavailable ? 'var(--ink-muted)' : failed ? 'var(--status-error-fg)' :
          verified ? 'var(--status-success-fg)' : 'var(--ink-muted)'
        const name = values.name || item.name || item.check_id || item.id || item.criterion
        const text = item.summary || values.summary || item.reason || item.message
        const extras = { ...item }
        if (text === item.summary) delete extras.summary
        return (
          <div key={idx} className="flex items-start gap-2">
            <Icon aria-hidden="true" className="mt-0.5 size-4 shrink-0" style={{ color }} />
            <div className="flex-1 min-w-0 space-y-1">
              <div className="text-control font-medium">{String(name || `${t.checkPrefix} ${idx + 1}`)}</div>
              <div className="text-caption" style={{ color }}>
                {unavailable ? humanizeKey(status, locale) : failed ? STATUS_I18N[locale].failed :
                  verified ? STATUS_I18N[locale].success : String(status ?? t.unverified)}
              </div>
              {typeof text === 'string' && <ProseText text={text} locale={locale} />}
              {!isEmptyValue(extras) && (
                <InlineDisclosure label={humanizeKey('details', locale)}>
                  <EditorialValue value={extras} depth={2} locale={locale} />
                </InlineDisclosure>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

// Show what the record says before evidence paths, hashes and implementation details.
function SmartRecordItem({ obj, index, depth, locale, compareProposals }: {
  obj: Record<string, unknown>
  index: number
  depth: number
  locale: Locale
  compareProposals: boolean
}) {
  const t = UI_TEXT[locale]
  const fields = { ...obj }
  const titleKey = ['proposal_id', 'memory_id', 'title', 'target', 'name', 'source', 'kind', 'id']
    .find(key => typeof fields[key] === 'string' && fields[key])
  const title = titleKey ? String(fields[titleKey]) : `${t.recordPrefix} ${index + 1}`
  if (titleKey) delete fields[titleKey]
  const status = typeof fields.status === 'string' ? fields.status : null
  if (status) delete fields.status
  if (compareProposals && typeof fields.hypothesis === 'string' && fields.hypothesis.trim()) {
    const { hypothesis, change_object, expected_impact, verification, ...extras } = fields
    const details = { change_object, expected_impact, verification, ...extras }
    return (
      <div className="py-3 first:pt-0 last:pb-0 space-y-1.5">
        <div className="flex flex-wrap items-baseline justify-between gap-1 text-control font-semibold">
          {title}
          {status && <StatusPill status={status} locale={locale} compact />}
        </div>
        <ProseText text={hypothesis} limit={160} locale={locale} />
        {!isEmptyValue(details) && (
          <InlineDisclosure label={t.proposalDetails}>
            <EditorialValue value={details} depth={depth + 1} locale={locale} />
          </InlineDisclosure>
        )}
      </div>
    )
  }

  // Method-specific reflections and measured effects can be nested one level down.
  const content = isPlainObject(fields.content) ? { ...fields.content } : null
  const reflection = content?.reflection
  if (content && !isEmptyValue(reflection)) {
    delete content.reflection
    fields.content = content
  }
  const values = isPlainObject(fields.values) ? { ...fields.values } : null
  const delta = values && typeof values.metric_delta === 'number' &&
    (values.direction === 'min' || values.direction === 'max')
    ? formatDelta(values.metric_delta, 0, values.direction) : null
  if (values && delta) {
    delete values.metric_delta
    fields.values = values
  }

  const prose: [string, string][] = []
  for (const key of ['hypothesis', 'summary', 'fact', 'excerpt', 'change_object', 'expected_impact',
    'implementation_task', 'rationale', 'interpretation', 'recommendation', 'content']) {
    const value = fields[key]
    if (typeof value === 'string' && value.trim()) {
      prose.push([key, value])
      delete fields[key]
    }
  }

  return (
    <div className="py-3 first:pt-0 last:pb-0 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="text-control font-semibold [overflow-wrap:anywhere]">
          {titleKey === 'kind' ? humanizeToken(title) : title}
        </span>
        {status && <StatusPill status={status} locale={locale} compact />}
      </div>
      {delta && (
        <DeltaRow
          label={typeof values?.metric === 'string' ? `Δ ${metricLabel(values.metric)}` : humanizeKey('metric_delta', locale)}
          delta={delta}
        />
      )}
      {!isEmptyValue(reflection) && (
        <EditorialValue value={reflection} fieldKey="reflection" depth={depth + 1} locale={locale} />
      )}
      {prose.map(([key, text], i) => (
        <div key={key} className="space-y-0.5">
          {(i > 0 || key === 'hypothesis') && (
            <div className="text-caption font-medium text-[var(--ink-muted)]">{humanizeKey(key, locale)}</div>
          )}
          <ProseText text={text} limit={i === 0 ? 260 : 160} locale={locale} />
        </div>
      ))}
      {Object.entries(fields).filter(([, value]) => !isEmptyValue(value))
        .sort(([, a], [, b]) => Number(typeof a === 'object') - Number(typeof b === 'object')).map(([key, value]) =>
        typeof value === 'object' || (typeof value === 'string' && value.length > 120) ? (
          <InlineDisclosure key={key} label={humanizeKey(key, locale)} badge={countItems(value)}>
            <EditorialValue value={value} depth={depth + 1} fieldKey={key} locale={locale} />
          </InlineDisclosure>
        ) : <FieldRow key={key} fieldKey={key} value={value} locale={locale} />,
      )}
    </div>
  )
}

// Short values align to the opposite edge. Wrapped values start at the left margin.
function FieldRow({ fieldKey, value, locale }: { fieldKey: string; value: unknown; locale: Locale }) {
  const prose = typeof value === 'string' &&
    (value.length > 64 || value.includes('\n')) && !isHexOrProtocolString(value, fieldKey)
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 text-caption [overflow-wrap:anywhere]">
      <span className="text-[var(--ink-muted)]">{humanizeKey(fieldKey, locale)}</span>
      {prose ? (
        <div className="w-full"><ProseText text={value} locale={locale} /></div>
      ) : (
        <span className="min-w-0 text-[var(--ink-secondary)]">
          <EditorialScalar value={value} fieldKey={fieldKey} locale={locale} />
        </span>
      )}
    </div>
  )
}

function EditorialScalar({
  value,
  fieldKey,
  locale,
}: {
  value: unknown
  fieldKey?: string
  locale: Locale
}) {
  const t = UI_TEXT[locale]
  const statusLabels = STATUS_I18N[locale]

  if (typeof value === 'boolean') {
    return (
      <span
        className="inline-flex items-center text-caption font-medium px-1.5 rounded"
        style={{
          backgroundColor: value ? 'var(--status-success-bg)' : 'var(--status-error-bg)',
          color: value ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
        }}
      >
        {value ? t.trueLabel : t.falseLabel}
      </span>
    )
  }

  if (typeof value === 'number') {
    const formatted = formatSmartNumber(value, fieldKey)
    return (
      <span
        className="font-mono-num text-control font-semibold"
        style={{ color: 'var(--ink-primary)' }}
        title={formatted.title}
      >
        {formatted.text}
      </span>
    )
  }

  if (typeof value === 'string') {
    if (fieldKey === 'exploration_mode' && (value === 'open' || value === 'constrained')) {
      return (
        <span className="text-control text-[var(--ink-primary)]" title={value}>
          {locale === 'en' ? humanizeToken(value) : METHOD_I18N[locale][value]}
        </span>
      )
    }
    if (value in statusLabels) {
      return <StatusPill status={value} locale={locale} compact />
    }
    if (isHexOrProtocolString(value, fieldKey)) {
      const short = formatProtocolShort(value) || `${value.slice(0, 14)}…${value.slice(-8)}`
      return (
        <span
          className="font-mono-num text-caption px-1.5 rounded border"
          style={{
            backgroundColor: 'var(--bg-subtle)',
            borderColor: 'var(--border-hairline)',
            color: 'var(--ink-secondary)',
          }}
          title={value}
        >
          {short}
        </span>
      )
    }
    return (
      <span className="text-control" style={{ color: 'var(--ink-primary)' }}>
        {value}
      </span>
    )
  }

  return <span className="text-control">{String(value)}</span>
}

/**
 * Clean, flat editorial renderer (no nested card borders!)
 */
function EditorialValue({
  value,
  depth = 0,
  fieldKey,
  locale,
}: {
  value: unknown
  depth?: number
  fieldKey?: string
  locale: Locale
}) {
  const t = UI_TEXT[locale]

  if (isEmptyValue(value)) {
    return (
      <p className="text-control italic py-1" style={{ color: 'var(--ink-muted)' }}>
        {depth === 0 ? t.emptyStepContent : t.noRecords}
      </p>
    )
  }

  if (typeof value === 'string') {
    if (value in STATUS_I18N[locale] || isHexOrProtocolString(value, fieldKey)) {
      return <EditorialScalar value={value} fieldKey={fieldKey} locale={locale} />
    }
    return <ProseText text={value} limit={340} locale={locale} />
  }

  if (typeof value !== 'object') {
    return <EditorialScalar value={value} fieldKey={fieldKey} locale={locale} />
  }

  if (Array.isArray(value)) {
    if (fieldKey === 'intent_checks' || fieldKey === 'mechanism_checks' ||
        (fieldKey === 'checks' && value.some(isPlainObject))) {
      return <CheckMatrix items={value} locale={locale} />
    }

    // Keep instructions in reading order, even when each one is short enough for a tag.
    if (
      value.every((v) => typeof v === 'string') &&
      (['constraints', 'checks'].includes(fieldKey ?? '') || value.some((v) => v.length >= 90 && !isHexOrProtocolString(v)))
    ) {
      return (
        <ol className="space-y-3">
          {value.map((text, i) => (
            <li key={i} className="grid grid-cols-[1.25rem_minmax(0,1fr)] items-baseline gap-2">
              <span className="text-caption tabular-nums font-medium text-[var(--ink-muted)]" aria-hidden="true">
                {String(i + 1).padStart(2, '0')}
              </span>
              <ProseText text={text} limit={340} locale={locale} />
            </li>
          ))}
        </ol>
      )
    }

    // String pill list
    if (value.every((v) => typeof v === 'string' && v.length < 90)) {
      return (
        <div className="flex flex-wrap gap-1.5">
          {value.map((item, i) => (
            <span
              key={i}
              className="text-caption font-mono-num px-2 py-0.5 rounded-md border [overflow-wrap:anywhere]"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-secondary)',
              }}
            >
              {item as string}
            </span>
          ))}
        </div>
      )
    }

    return (
      <div className="divide-y" style={{ borderColor: 'var(--border-hairline)' }}>
        {value.map((item, idx) =>
          isPlainObject(item) ? (
            <SmartRecordItem
              key={idx}
              compareProposals={value.length > 1 && (fieldKey === 'proposals' || fieldKey === 'otherProposals')}
              obj={item}
              index={idx}
              depth={depth + 1}
              locale={locale}
            />
          ) : (
            <div key={idx} className="py-2">
              <EditorialValue value={item} depth={depth + 1} locale={locale} />
            </div>
          ),
        )}
      </div>
    )
  }

  if (isPlainObject(value)) {
    const entries = Object.entries(value).filter(([, v]) => !isEmptyValue(v))
    if (entries.length === 0) {
      return (
        <p className="text-control italic py-1" style={{ color: 'var(--ink-muted)' }}>
          {t.noRecords}
        </p>
      )
    }

    // Separate scalar key-values vs narrative strings vs nested sections
    const proseEntries: [string, string][] = []
    const scalarEntries: [string, unknown][] = []
    const nestedEntries: [string, unknown][] = []

    for (const [k, v] of entries) {
      if (typeof v === 'object' && v !== null) {
        nestedEntries.push([k, v])
      } else if (typeof v === 'string' && v.length > 64 && !isHexOrProtocolString(v, k)) {
        proseEntries.push([k, v])
      } else {
        scalarEntries.push([k, v])
      }
    }

    return (
      <div className={depth === 0 ? 'space-y-3' : 'space-y-1.5'}>
        {/* Narrative summaries first */}
        {proseEntries.map(([k, text]) => (
          <div key={k} className="space-y-1">
            <div
              className="text-caption font-medium"
              style={{ color: 'var(--ink-muted)' }}
            >
              {humanizeKey(k, locale)}
            </div>
            <ProseText text={text} limit={340} locale={locale} />
          </div>
        ))}

        {scalarEntries.length > 0 && (
          <div className="space-y-2">
            {scalarEntries.map(([k, v]) => (
              <FieldRow key={k} fieldKey={k} value={v} locale={locale} />
            ))}
          </div>
        )}

        {/* Top-level nested sections with clean hairline headers */}
        {nestedEntries.map(([k, v]) => {
          const defaultOpen =
            depth < 1 && !['context', 'source', 'checkpoint', 'scenario', 'sources'].includes(k)
          const count = countItems(v)

          if (depth === 0) {
            return (
              <TopSection
                key={k}
                title={humanizeKey(k, locale)}
                count={count}
                defaultOpen={defaultOpen}
              >
                <EditorialValue value={v} depth={depth + 1} fieldKey={k} locale={locale} />
              </TopSection>
            )
          }

          return (
            <InlineDisclosure
              key={k}
              label={humanizeKey(k, locale)}
              badge={count}
              defaultOpen={defaultOpen}
            >
              <EditorialValue value={v} depth={depth + 1} fieldKey={k} locale={locale} />
            </InlineDisclosure>
          )
        })}
      </div>
    )
  }

  return <span className="text-control">{String(value)}</span>
}

function TopSection({
  title,
  count,
  defaultOpen,
  children,
}: {
  title: string
  count: number | null
  defaultOpen: boolean
  children: React.ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  return (
    <section
      className="pt-3 border-t first:pt-0 first:border-t-0"
      style={{ borderColor: 'var(--border-hairline)' }}
    >
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between gap-2 rounded-md text-left text-[var(--ink-primary)] hover:text-[var(--rust)] active:underline"
      >
        <span className="flex flex-1 justify-between items-center gap-1.5 min-w-0">
          <span className="text-control font-semibold [overflow-wrap:anywhere]">
            {title}
          </span>
          {count !== null && (
            <span className="text-caption tabular-nums text-[var(--ink-muted)]">{count}</span>
          )}
        </span>
        {open ? (
          <ChevronDown className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
        ) : (
          <ChevronRight className="w-3.5 h-3.5" style={{ color: 'var(--ink-muted)' }} />
        )}
      </button>
      {open && <div className="mt-2.5 animate-fade-in">{children}</div>}
    </section>
  )
}

function EventTimeline({ events, locale }: { events: WorkflowEvent[]; locale: Locale }) {
  const t = UI_TEXT[locale]
  const stepLabels = STEP_I18N[locale]

  if (!events || events.length === 0) {
    return (
      <p className="text-control italic py-4 text-center" style={{ color: 'var(--ink-muted)' }}>
        {t.noRecords}
      </p>
    )
  }

  return (
    <div className="relative pl-4 space-y-3">
      <div
        className="absolute left-[7px] top-2 bottom-2 w-px"
        style={{ backgroundColor: 'var(--border-strong)' }}
      />

      {events.map((ev, idx) => {
        const seq = typeof ev.sequence === 'number' ? ev.sequence : idx + 1
        const ts = typeof ev.timestamp === 'number' ? ev.timestamp : null
        const prevTs =
          idx > 0 && typeof events[idx - 1].timestamp === 'number'
            ? (events[idx - 1].timestamp as number)
            : null
        const deltaSec = ts !== null && prevTs !== null && ts >= prevTs ? ts - prevTs : null

        const details = isPlainObject(ev.details) ? ev.details : {}
        const innerDetails = isPlainObject(details.details) ? details.details : null
        const status = typeof details.status === 'string' ? details.status : undefined
        const stepId = typeof details.step === 'string' ? details.step : undefined
        const roundId = typeof details.round_id === 'string' ? details.round_id : undefined
        const scopeId =
          innerDetails && typeof innerDetails.scope_id === 'string'
            ? innerDetails.scope_id
            : undefined

        const extraPayload: Record<string, unknown> = {}
        if (innerDetails) {
          for (const [k, v] of Object.entries(innerDetails)) {
            if (k === 'scope_id' || isEmptyValue(v)) continue
            extraPayload[k] = v
          }
        }
        const hasExtra = Object.keys(extraPayload).length > 0

        return (
          <div key={`${seq}-${idx}`} className="relative">
            <span
              className="absolute -left-[13px] top-3.5 w-2.5 h-2.5 rounded-full border-2"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor:
                  status === 'running'
                    ? 'var(--status-running-dot)'
                    : status === 'failed'
                      ? 'var(--status-error-dot)'
                      : 'var(--accent)',
              }}
            />

            <div
              className="rounded-xl border p-3 space-y-2"
              style={{
                backgroundColor: 'var(--bg-surface)',
                borderColor: 'var(--border-hairline)',
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  {status ? (
                    <StatusPill status={status} locale={locale} compact />
                  ) : (
                    <span
                      className="text-caption font-mono-num uppercase px-1.5 py-0.5 rounded"
                      style={{
                        backgroundColor: 'var(--bg-subtle)',
                        color: 'var(--ink-secondary)',
                      }}
                    >
                      {ev.kind || 'event'}
                    </span>
                  )}
                  <span className="text-caption font-mono-num" style={{ color: 'var(--ink-muted)' }}>
                    #{seq}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-2 text-caption font-mono-num">
                  {deltaSec !== null && deltaSec > 0 && (
                    <span
                      className="px-1.5 rounded"
                      style={{
                        backgroundColor: 'var(--accent-soft)',
                        color: 'var(--accent)',
                      }}
                    >
                      +{formatHumanDuration(deltaSec)}
                    </span>
                  )}
                  {ts !== null && (
                    <span
                      className="inline-flex items-center gap-1"
                      style={{ color: 'var(--ink-secondary)' }}
                      title={`Unix: ${ts}`}
                    >
                      <Clock className="w-3 h-3" style={{ color: 'var(--ink-muted)' }} />
                      {formatTimestamp(ts)}
                    </span>
                  )}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 text-caption">
                {stepId && (
                  <span
                    className="px-2 py-0.5 rounded-md border font-medium"
                    style={{
                      backgroundColor: 'var(--bg-subtle)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-primary)',
                    }}
                  >
                    {stepLabels[stepId] || stepId}
                  </span>
                )}
                {roundId && (
                  <span
                    className="px-1.5 py-0.5 rounded-md font-mono-num border"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    round {roundId}
                  </span>
                )}
                {scopeId && scopeId !== roundId && (
                  <span
                    className="px-1.5 py-0.5 rounded-md font-mono-num border"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      borderColor: 'var(--border-hairline)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    scope {scopeId}
                  </span>
                )}
              </div>

              {hasExtra && (
                <InlineDisclosure
                  label={locale === 'en' ? 'Metadata' : '事件元数据'}
                  defaultOpen={false}
                >
                  <EditorialValue value={extraPayload} depth={1} locale={locale} />
                </InlineDisclosure>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}

// Render each named group once. Unknown steps and non-object outputs use the general view.
function StepOutput({ snapshot, locale, onPreviewArtifact }: Pick<StepInspectorProps, 'snapshot' | 'locale' | 'onPreviewArtifact'>) {
  const sections = useMemo(() => stepOutputSections(snapshot), [snapshot])
  const { run, number, detail, trends } = snapshot
  const t = UI_TEXT[locale]
  if (!sections.length) return <EditorialValue value={detail.output} locale={locale} />

  return (
    <div className="space-y-4">
      {sections.map(({ key, fields, collapsed }) => {
        const entries = Object.entries(fields).filter(([, value]) => !isEmptyValue(value))
        const single = entries.length === 1 && entries[0][0] === key
        const count = single && Array.isArray(fields[key]) ? fields[key].length : null
        return (
          <TopSection key={key} title={humanizeKey(key, locale)} count={count} defaultOpen={!collapsed}>
            <div className="space-y-2">
              {entries.map(([field, value]) => {
                if ((field === 'log' || field === 'check_log') && typeof value === 'string') {
                  const path = value.replaceAll('\\', '/')
                  // Preview only an exact artifact supplied by the workbench, never an arbitrary output path.
                  const link = snapshot.links.find(file => path === file ||
                    (file.startsWith('rounds/') && path.endsWith('/' + file)))
                  if (link) return (
                    <button
                      key={field}
                      type="button"
                      onClick={() => onPreviewArtifact(link)}
                      title={value}
                      className="inline-flex max-w-full items-center gap-1.5 text-control text-left text-[var(--rust)] hover:underline active:underline"
                    >
                      <FileText className="size-3.5 shrink-0" />
                      <span>{link.split('/').slice(-2).join('/')}</span>
                    </button>
                  )
                }
                if (key === 'metrics' && field === run.metric && typeof value === 'number') {
                  // Only compare a measured formal result with the baseline.
                  const formal = snapshot.result?.kind !== 'probe' && trends.some(point =>
                    point.round === number && point.kind === 'formal' && point.status === 'success' &&
                    point.metrics?.[field] === value)
                  const delta = formal ? formatDelta(value, run.baseline, run.direction) : null
                  return (
                    <div key={field} className="space-y-1 tabular-nums">
                      <div className="flex flex-wrap items-baseline justify-between gap-x-2">
                        <span className="text-control text-[var(--ink-secondary)]" title={field}>{metricLabel(field)}</span>
                        <strong className="text-title font-semibold">{formatMetric(value)}</strong>
                      </div>
                      {delta && <DeltaRow label={t.vsBaseline} delta={delta} />}
                    </div>
                  )
                }
                if (field === 'metric_delta') {
                  const change = isPlainObject(value) ? value[run.metric] : value
                  const delta = typeof change === 'number' ? formatDelta(change, 0, run.direction) : null
                  if (delta && (!isPlainObject(value) || Object.keys(value).length === 1)) {
                    return <DeltaRow key={field} label={humanizeKey(field, locale)} delta={delta} />
                  }
                }
                if (single) {
                  return <EditorialValue key={field} fieldKey={field} depth={1} value={value} locale={locale} />
                }
                if (typeof value !== 'object') {
                  return <FieldRow key={field} fieldKey={field} value={value} locale={locale} />
                }
                return (
                  <InlineDisclosure
                    key={field} label={humanizeKey(field, locale)} badge={countItems(value)}
                    defaultOpen={field === 'metrics' || field === 'blockers'}
                  >
                    <EditorialValue fieldKey={field} depth={1} value={value} locale={locale} />
                  </InlineDisclosure>
                )
              })}
            </div>
          </TopSection>
        )
      })}
    </div>
  )
}

function DeltaRow({ label, delta }: { label: string; delta: NonNullable<ReturnType<typeof formatDelta>> }) {
  const color = delta.neutral ? 'var(--ink-muted)' : delta.positive ? 'var(--status-success-fg)' : 'var(--status-error-fg)'
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-2 text-caption text-[var(--ink-muted)]">
      <span>{label}</span>
      <span className="font-medium tabular-nums text-control" style={{ color }}>{delta.text}</span>
    </div>
  )
}

function ArtifactsBrowser({
  links,
  onPreviewArtifact,
  locale,
}: {
  links: string[]
  onPreviewArtifact: (path: string) => void
  locale: Locale
}) {
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<ArtifactFilter>('all')
  const t = UI_TEXT[locale]

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase()
    return links.filter((p) => {
      const lower = p.toLowerCase()
      if (filter === 'logs' && !lower.endsWith('.log') && !lower.endsWith('.txt')) return false
      if (
        filter === 'code' &&
        !lower.endsWith('.py') &&
        !lower.endsWith('.diff') &&
        !lower.endsWith('.patch')
      )
        return false
      if (
        filter === 'data' &&
        !lower.endsWith('.json') &&
        !lower.endsWith('.yaml') &&
        !lower.endsWith('.yml') &&
        !lower.endsWith('.md')
      )
        return false
      return !q || lower.includes(q)
    })
  }, [links, query, filter])

  return (
    <div className="space-y-3">
      <div className="relative">
        <Search
          className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none"
          style={{ color: 'var(--ink-muted)' }}
        />
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder={locale === 'en' ? 'Filter artifacts by filename…' : '按文件名筛选产物…'}
          className="w-full pl-8 pr-2.5 py-1.5 text-caption rounded-lg border placeholder:text-[var(--ink-muted)]"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
            color: 'var(--ink-primary)',
          }}
        />
      </div>

      <div className="flex flex-wrap items-center gap-1">
        {(
          [
            ['all', locale === 'en' ? 'All' : '全部'],
            ['logs', locale === 'en' ? 'Logs' : '日志'],
            ['code', locale === 'en' ? 'Code & Diff' : '代码 / Diff'],
            ['data', locale === 'en' ? 'JSON / Docs' : '计划 / JSON'],
          ] as [ArtifactFilter, string][]
        ).map(([key, label]) => {
          const active = filter === key
          return (
            <button
              key={key}
              type="button"
              onClick={() => setFilter(key)}
              aria-pressed={active}
              className="px-1.5 py-0.5 text-caption rounded-md transition-colors cursor-pointer"
              style={{
                backgroundColor: active ? 'var(--accent-soft)' : 'transparent',
                color: active ? 'var(--accent)' : 'var(--ink-muted)',
                fontWeight: active ? 600 : 500,
              }}
            >
              {label}
            </button>
          )
        })}
      </div>

      {filtered.length === 0 ? (
        <p className="text-control py-8 text-center" style={{ color: 'var(--ink-muted)' }}>
          {t.noArtifacts}
        </p>
      ) : (
        <div
          className="divide-y rounded-xl border overflow-hidden"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
          }}
        >
          {filtered.map((filePath) => (
            <button
              key={filePath}
              type="button"
              onClick={() => onPreviewArtifact(filePath)}
              className="w-full flex items-center gap-2.5 px-3 py-2 text-left transition-colors cursor-pointer hover:bg-black/[0.02] dark:hover:bg-white/[0.03]"
            >
              <FileText className="w-3.5 h-3.5 shrink-0" style={{ color: 'var(--accent)' }} />
              <span
                className="text-caption font-mono-num min-w-0 [overflow-wrap:anywhere] flex-1"
                style={{ color: 'var(--ink-primary)' }}
              >
                {filePath}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

function InspectorJson({ value, locale }: { value: unknown; locale: Locale }) {
  const t = UI_TEXT[locale]
  const [showRawJson, setShowRawJson] = useState(false)
  const [copied, setCopied] = useState<'ok' | 'failed' | null>(null)
  const rawJsonText = useMemo(() => JSON.stringify(value ?? null, null, 2), [value])
  useEffect(() => {
    if (!copied) return
    const timeout = window.setTimeout(() => setCopied(null), 1800)
    return () => window.clearTimeout(timeout)
  }, [copied])

  const copyJson = async () => {
    try {
      await navigator.clipboard.writeText(rawJsonText)
      setCopied('ok')
    } catch {
      setShowRawJson(true)
      setCopied('failed')
    }
  }

  return (
    <div
      className="pt-3 border-t"
      style={{ borderColor: 'var(--border-hairline)' }}
    >
      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={() => setShowRawJson((v) => !v)}
          aria-expanded={showRawJson}
          className="inline-flex items-center gap-1.5 text-caption font-medium hover:underline"
          style={{ color: 'var(--ink-muted)' }}
        >
          <span>{t.rawJson}</span>
          {showRawJson ? (
            <ChevronDown className="w-3.5 h-3.5" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5" />
          )}
        </button>
        <button
          type="button"
          onClick={copyJson}
          className="inline-flex items-center gap-1 text-caption px-1.5 -mr-1.5 py-1 rounded-md text-[var(--ink-muted)] hover:bg-[var(--bg-hover)] active:bg-[var(--bg-pressed)]"
        >
          {copied === 'ok' ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
          <span role="status">{copied === 'ok' ? t.copied : t.copy}</span>
        </button>
      </div>
      {copied === 'failed' && <p role="status" className="mt-2 text-caption text-[var(--status-error-fg)]">{t.copyFailed}</p>}
      {showRawJson && (
        <pre
          tabIndex={0}
          aria-label={t.rawJson}
          onKeyDown={(e) => e.stopPropagation()}
          className="mt-2 p-3 rounded-xl border text-caption leading-relaxed font-mono-num overflow-auto max-h-[340px] m-0"
          style={{
            backgroundColor: 'var(--bg-surface)',
            borderColor: 'var(--border-hairline)',
            color: 'var(--ink-secondary)',
          }}
        >
          {rawJsonText}
        </pre>
      )}
    </div>
  )
}

export function StepInspector({
  snapshot,
  activeTab,
  onTabChange,
  onPreviewArtifact,
  locale,
  collapsed = false,
  onToggleCollapse,
}: StepInspectorProps) {
  const t = UI_TEXT[locale]

  const { detail, statuses, links } = snapshot
  const stepStatus = statuses[detail.node] || 'pending'
  const localizedStepTitle = STEP_I18N[locale][detail.node] || detail.label

  // Extract concise step quick-meta (method + duration) for the header strip
  const checkpointObj = isPlainObject(detail.checkpoint) ? detail.checkpoint : null
  const methodObj = checkpointObj && isPlainObject(checkpointObj.method) ? checkpointObj.method : null
  const methodId = methodObj && typeof methodObj.id === 'string' ? methodObj.id : null
  const methodDisplay = methodId ? METHOD_I18N[locale][methodId] || methodId : null

  const stepEvents = detail.events || []
  const stepDurationSec = useMemo(() => {
    const timestamps = stepEvents
      .map((e) => (typeof e.timestamp === 'number' ? e.timestamp : null))
      .filter((n): n is number => n !== null)
    if (timestamps.length < 2) return null
    const span = Math.max(...timestamps) - Math.min(...timestamps)
    return span >= 0 ? span : null
  }, [stepEvents])

  const tabData =
    activeTab === 'output'
      ? detail.output
      : activeTab === 'input'
        ? detail.input
        : activeTab === 'events'
          ? detail.events
          : detail.checkpoint

  const tabs: { key: InspectorTab; label: string; count?: number }[] = [
    { key: 'output', label: t.tabOutput },
    { key: 'input', label: t.tabInput },
    { key: 'events', label: t.tabEvents, count: stepEvents.length },
    { key: 'artifacts', label: locale === 'en' ? 'Files' : t.tabArtifacts, count: links.length },
  ]

  if (collapsed && onToggleCollapse) {
    return (
      <aside
        className="glass-rail w-12 shrink-0 flex flex-col items-center py-3 gap-2.5 border-l h-full select-none"
        style={{
          borderColor: 'var(--border-hairline)',
        }}
      >
        <button
          type="button"
          onClick={onToggleCollapse}
          title={locale === 'en' ? 'Expand step inspector' : '展开步骤详情栏'}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: 'var(--ink-secondary)' }}
        >
          <PanelRightOpen className="w-4 h-4" />
        </button>

        <div
          className="w-6 h-px"
          style={{ backgroundColor: 'var(--border-hairline)' }}
        />

        <div
          className="text-caption font-mono-num font-semibold px-1.5 py-0.5 rounded"
          style={{ backgroundColor: 'var(--bg-hover)', color: 'var(--ink-secondary)' }}
          title={localizedStepTitle}
        >
          {snapshot.number === 0 ? 'B' : `R${snapshot.number}`}
        </div>

        {/* Quick-jump icons that expand directly into Output / Events / Files */}
        <button
          type="button"
          onClick={() => {
            onTabChange('output')
            onToggleCollapse()
          }}
          title={`${t.tabOutput} · ${localizedStepTitle}`}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: activeTab === 'output' ? 'var(--ink-primary)' : 'var(--ink-muted)' }}
        >
          <Sparkles className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={() => {
            onTabChange('events')
            onToggleCollapse()
          }}
          title={`${t.tabEvents} (${stepEvents.length})`}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: activeTab === 'events' ? 'var(--ink-primary)' : 'var(--ink-muted)' }}
        >
          <Activity className="w-3.5 h-3.5" />
        </button>

        <button
          type="button"
          onClick={() => {
            onTabChange('artifacts')
            onToggleCollapse()
          }}
          title={`${t.tabArtifacts} (${links.length})`}
          className="p-2 rounded-lg transition-colors hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
          style={{ color: activeTab === 'artifacts' ? 'var(--ink-primary)' : 'var(--ink-muted)' }}
        >
          <FileText className="w-3.5 h-3.5" />
        </button>
      </aside>
    )
  }

  return (
    <aside
      aria-label={t.inspectorEyebrow}
      className="glass-rail flex flex-col h-full border-l border-[var(--border-hairline)] overflow-hidden"
    >
      <div className="px-4 pt-4 border-b border-[var(--border-hairline)] shrink-0">
        <div className="flex items-center gap-2">
          <h2 className="min-w-0 flex-1 text-section font-semibold leading-snug [overflow-wrap:anywhere]" title={detail.node}>
            {localizedStepTitle}
          </h2>
          <StatusPill status={stepStatus} locale={locale} compact />
          {onToggleCollapse && (
            <button
              type="button"
              onClick={onToggleCollapse}
              title={locale === 'en' ? 'Collapse step inspector' : '收起步骤详情栏'}
              className="btn-quiet shrink-0 p-1 -mr-1 rounded-md"
            >
              <PanelRightClose className="size-3.5" />
            </button>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1 mt-1.5 text-caption tabular-nums text-[var(--ink-muted)]">
          <span>{snapshot.number === 0 ? t.baseTab : `R${snapshot.number}`}</span>
          {stepDurationSec !== null && (
            <span className="inline-flex items-center gap-1">
              <Clock className="size-3" />
              {formatHumanDuration(stepDurationSec)}
            </span>
          )}
          <button
            type="button"
            onClick={() => onTabChange(activeTab === 'checkpoint' ? 'output' : 'checkpoint')}
            title={locale === 'en' ? 'Inspect method & checkpoint details' : '查看方法与检查点详情'}
            aria-pressed={activeTab === 'checkpoint'}
            className="ml-auto inline-flex max-w-full items-center gap-1 rounded px-1 py-0.5 text-left hover:bg-[var(--bg-hover)] active:bg-[var(--bg-pressed)] aria-pressed:text-[var(--rust)]"
          >
            <span className="[overflow-wrap:anywhere]">
              {methodDisplay && <span className="sr-only">{t.tabMethod} </span>}
              <span className="font-medium">{methodDisplay || t.tabMethod}</span>
            </span>
            {activeTab === 'checkpoint' ? <ChevronDown className="size-3 shrink-0" /> : <ChevronRight className="size-3 shrink-0" />}
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-x-1 mt-2 -mx-1.5 -mb-px">
          {tabs.map((tabItem) => {
            const active = activeTab === tabItem.key
            return (
              <button
                key={tabItem.key}
                type="button"
                onClick={() => onTabChange(tabItem.key)}
                aria-pressed={active}
                className="inline-flex items-center gap-1 px-1.5 py-1.5 text-caption border-b-2 whitespace-nowrap hover:bg-[var(--bg-hover)] active:bg-[var(--bg-pressed)]"
                style={{
                  borderColor: active ? 'var(--accent)' : 'transparent',
                  color: active ? 'var(--ink-primary)' : 'var(--ink-muted)',
                  fontWeight: active ? 600 : 500,
                }}
              >
                <span>{tabItem.label}</span>
                {typeof tabItem.count === 'number' && tabItem.count > 0 && (
                  <span className="font-normal tabular-nums text-[var(--ink-muted)]">{tabItem.count}</span>
                )}
              </button>
            )
          })}
        </div>
      </div>

      {/* Scrollable Flat Editorial Body */}
      <div
        key={JSON.stringify([snapshot.run.id, snapshot.number, detail.node, activeTab])}
        className="flex-1 overflow-y-auto p-4 space-y-4 [overflow-wrap:anywhere]"
      >
        {activeTab === 'artifacts' ? (
          <ArtifactsBrowser
            links={links}
            onPreviewArtifact={onPreviewArtifact}
            locale={locale}
          />
        ) : activeTab === 'events' ? (
          <EventTimeline events={stepEvents} locale={locale} />
        ) : activeTab === 'output' ? (
          <StepOutput snapshot={snapshot} locale={locale} onPreviewArtifact={onPreviewArtifact} />
        ) : (
          <>
            {activeTab === 'checkpoint' && (
              <code className="block text-caption text-[var(--ink-muted)]">{detail.node}</code>
            )}
            <EditorialValue value={tabData ?? null} locale={locale} />
          </>
        )}

        {activeTab !== 'artifacts' && <InspectorJson value={tabData} locale={locale} />}
      </div>

      {/* Subtle keyboard navigation footer */}
      <div
        className="px-4 py-2 border-t text-caption flex items-center justify-between shrink-0 select-none"
        style={{
          borderColor: 'var(--border-hairline)',
          color: 'var(--ink-muted)',
        }}
      >
        <span>{locale === 'en' ? 'Step navigation' : '快速巡检步骤'}</span>
        <span className="font-mono-num">← / →</span>
      </div>
    </aside>
  )
}
