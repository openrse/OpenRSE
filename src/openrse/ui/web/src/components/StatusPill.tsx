import { STATUS_I18N, type Locale } from '../lib/i18n'

interface StatusPillProps {
  status: string
  locale: Locale
  compact?: boolean
}

export function getStatusTone(status: string): {
  fg: string
  bg: string
  border: string
  dot: string
  running: boolean
} {
  if (status === 'running' || status === 'queued') {
    return {
      fg: 'var(--status-running-fg)',
      bg: 'var(--status-running-bg)',
      border: 'var(--status-running-border)',
      dot: 'var(--status-running-dot)',
      running: status === 'running',
    }
  }
  if (status === 'completed' || status === 'success') {
    return {
      fg: 'var(--status-success-fg)',
      bg: 'var(--status-success-bg)',
      border: 'var(--status-success-border)',
      dot: 'var(--status-success-dot)',
      running: false,
    }
  }
  if (status === 'failed' || status === 'interrupted' || status === 'stopped') {
    return {
      fg: 'var(--status-error-fg)',
      bg: 'var(--status-error-bg)',
      border: 'var(--status-error-border)',
      dot: 'var(--status-error-dot)',
      running: false,
    }
  }
  return {
    fg: 'var(--status-muted-fg)',
    bg: 'var(--status-muted-bg)',
    border: 'var(--status-muted-border)',
    dot: 'var(--status-muted-dot)',
    running: false,
  }
}

export function StatusPill({ status, locale, compact = false }: StatusPillProps) {
  const tone = getStatusTone(status)
  const label = STATUS_I18N[locale][status] || status

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium whitespace-nowrap ${
        compact ? 'px-2 py-0.5 text-caption' : 'px-2.5 py-0.5 text-control'
      }`}
      style={{
        color: tone.fg,
        backgroundColor: tone.bg,
        borderColor: tone.border,
      }}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full shrink-0 ${tone.running ? 'dot-running' : ''}`}
        style={{ backgroundColor: tone.dot }}
      />
      {label}
    </span>
  )
}
