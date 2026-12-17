import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { X } from 'lucide-react'
import { UI_TEXT, type Locale } from '../lib/i18n'

interface WorkbenchDialogProps {
  id: string
  title: string
  locale: Locale
  onClose: () => void
  drawer?: boolean
  locked?: boolean
  ownHeader?: boolean
  children: ReactNode
}

export function WorkbenchDialog({
  id, title, locale, onClose, drawer, locked, ownHeader, children,
}: WorkbenchDialogProps) {
  const ref = useRef<HTMLDialogElement>(null)
  useLayoutEffect(() => {
    const dialog = ref.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])

  return (
    <dialog
      ref={ref}
      id={id}
      role="dialog"
      aria-label={ownHeader ? title : undefined}
      aria-labelledby={ownHeader ? undefined : `${id}-title`}
      className={`workbench-dialog ${drawer ? 'is-drawer' : ''}`}
      onCancel={(e) => {
        e.preventDefault()
        if (!locked) onClose()
      }}
      onClick={(e) => {
        if (!locked && e.target === e.currentTarget) onClose()
      }}
    >
      <div className="modal-surface dialog-panel animate-fade-in">
        {!ownHeader && (
          <header className="dialog-header">
            <h2 id={`${id}-title`} className="font-display text-title font-semibold">{title}</h2>
            <button type="button" onClick={onClose} disabled={locked}
              className="btn-quiet rounded-lg p-2 -mr-2" aria-label={UI_TEXT[locale].closeDialog}>
              <X className="size-4" />
            </button>
          </header>
        )}
        {children}
      </div>
    </dialog>
  )
}
