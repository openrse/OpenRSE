import { useEffect, useState } from 'react'
import { X, Copy, Check, FileCode2 } from 'lucide-react'
import { WorkbenchDialog } from './WorkbenchDialog'
import { UI_TEXT, type Locale } from '../lib/i18n'

interface ArtifactModalProps {
  open: boolean
  filePath: string
  content: string
  partial: boolean
  loading: boolean
  error: string | null
  onClose: () => void
  locale: Locale
}

export function ArtifactModal({ open, ...preview }: ArtifactModalProps) {
  return open ? <ArtifactPreview {...preview} /> : null
}

function ArtifactPreview({
  filePath, content, partial, loading, error, onClose, locale,
}: Omit<ArtifactModalProps, 'open'>) {
  const t = UI_TEXT[locale]
  const [copied, setCopied] = useState<'ok' | 'failed' | null>(null)
  const isDiff = filePath.endsWith('.diff') || filePath.endsWith('.patch')

  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(null), 1800)
    return () => window.clearTimeout(timer)
  }, [copied])

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(content)
      setCopied('ok')
    } catch {
      setCopied('failed')
    }
  }

  return (
    <WorkbenchDialog id="artifact-preview" title={filePath} locale={locale} onClose={onClose} ownHeader>
      <header
        className="flex shrink-0 items-center gap-3 border-b px-[var(--gutter)] py-3"
        style={{ backgroundColor: 'var(--bg-subtle)', borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex flex-1 min-w-0 items-start gap-2">
          <FileCode2 className="mt-0.5 size-4 shrink-0 text-[var(--accent)]" />
          <div className="min-w-0">
            <h2 className="font-mono-num text-control font-semibold break-all max-h-24 overflow-auto" title={filePath}>
              {filePath}
            </h2>
            {partial && (
              <span className="text-caption text-[var(--status-running-fg)]">{t.partialBadge}</span>
            )}
          </div>
        </div>
        {!loading && !error && content && (
          <button type="button" onClick={handleCopy} aria-live="polite"
            className="btn-quiet rounded-lg inline-flex shrink-0 items-center gap-1.5 p-2">
            {copied === 'ok' ? <Check className="size-3.5" /> : <Copy className="size-3.5" />}
            {copied === 'ok' ? t.copied : t.copy}
          </button>
        )}
        <button type="button" onClick={onClose} aria-label={t.closeDialog}
          className="btn-quiet rounded-lg p-2 -mr-2 shrink-0">
          <X className="size-4" />
        </button>
      </header>
      {copied === 'failed' && (
        <p role="status" className="px-[var(--gutter)] pt-2 text-caption text-[var(--status-error-fg)]">{t.copyFailed}</p>
      )}
      <div className="dialog-content flex-auto" style={{ backgroundColor: 'var(--bg-canvas)' }}>
        {loading ? (
          <div className="dialog-placeholder" role="status">{t.loadingArtifact}</div>
        ) : error ? (
          <div role="alert" className="text-[var(--status-error-fg)]">{error}</div>
        ) : !content ? (
          <div className="dialog-placeholder">{t.emptyArtifact}</div>
        ) : isDiff ? (
          <pre className="m-0 font-mono-num text-control leading-relaxed">
            {content.split('\n').map((line, i) => {
              const isAdd = line.startsWith('+') && !line.startsWith('+++')
              const isDel = line.startsWith('-') && !line.startsWith('---')
              const isHunk = line.startsWith('@@')
              return (
                <div
                  key={i}
                  className="px-2 whitespace-pre-wrap break-all"
                  style={{
                    backgroundColor: isAdd
                      ? 'var(--status-success-bg)'
                      : isDel
                        ? 'var(--status-error-bg)'
                        : 'transparent',
                    color: isAdd
                      ? 'var(--status-success-fg)'
                      : isDel
                        ? 'var(--status-error-fg)'
                        : isHunk
                          ? 'var(--accent)'
                          : 'var(--ink-primary)',
                  }}
                >
                  {line || ' '}
                </div>
              )
            })}
          </pre>
        ) : (
          <pre
            className="m-0 font-mono-num text-control leading-relaxed whitespace-pre-wrap"
            style={{ color: 'var(--ink-primary)' }}
          >
            {content}
          </pre>
        )}
      </div>
    </WorkbenchDialog>
  )
}
