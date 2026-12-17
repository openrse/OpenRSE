import type { MethodCatalogItem, TaskTemplate } from '../types'
import { DEFAULT_PHASES } from '../lib/constants'
import { COMPOSABLE_STEPS, isMethodDisabled, selectedLeaves } from '../lib/formLogic'
import { METHOD_I18N, PHASE_I18N, STEP_I18N, UI_TEXT, type Locale } from '../lib/i18n'

interface MethodSetupProps {
  task: TaskTemplate
  definition: string
  catalog: MethodCatalogItem[]
  selections: Record<string, string | string[]>
  overrides: Record<string, string>
  onSelect: (step: string, value: string | string[]) => void
  onHarness: (key: string, value: string) => void
  locale: Locale
}

const steps = DEFAULT_PHASES.flatMap(phase => phase.nodes.map(([id]) => id))

export function MethodSetup({
  task, definition, catalog, selections, overrides, onSelect, onHarness, locale,
}: MethodSetupProps) {
  const t = UI_TEXT[locale]
  const names = METHOD_I18N[locale]
  const labels = STEP_I18N[locale]
  const methodName = (m: MethodCatalogItem) => {
    if (m.method_id !== 'default') return names[m.method_id] || m.method_id
    if (m.kind === 'composite') return t.compositeDefault
    const id = m.components?.[0]?.method_id
    return id ? `${t.methodDefault} · ${names[id] || id}` : t.methodDefault
  }

  return (
    <div className="method-setup">
      <nav aria-label={t.tabMethods} className="flex flex-wrap gap-x-4 gap-y-3 justify-between">
        {DEFAULT_PHASES.map((phase, index) => (
          <div key={phase.label}>
            <h3 className="text-control font-semibold mb-1.5">{PHASE_I18N[locale][index].label}</h3>
            <div className="flex gap-1">
              {phase.nodes.map(([step]) => (
                <button key={step} type="button" title={labels[step]} aria-label={labels[step]}
                  className="btn-pill font-mono-num size-8 rounded-md"
                  onClick={() => {
                    const control = document.getElementById(`builder-step-${step}`)
                    control?.focus({ preventScroll: true })
                    control?.scrollIntoView({ block: 'center' })
                  }}>
                  {steps.indexOf(step) + 1}
                </button>
              ))}
            </div>
          </div>
        ))}
      </nav>
      <p className="dialog-hint mt-2 mb-4">{t.methodsIntro}</p>
      {steps.map((step, i) => {
        const methods = catalog.filter(m => m.step === step)
        const current = selections[step] || 'default'
        const custom = Array.isArray(current)
        const choice = methods.find(m => m.method_id === current)
        const disabled = (m: MethodCatalogItem) => isMethodDisabled(m, task.adapter, definition)
        const components = choice?.kind === 'composite'
          ? choice.components.map(c => names[c.method_id] || c.method_id).join(locale === 'zh' ? '、' : ', ')
          : ''
        const leaves = selectedLeaves(step, selections, catalog)
        const description = choice?.description || (choice?.kind === 'alias' ? leaves[0]?.description : '')
        return (
          <div key={step} className="method-row">
            <label htmlFor={`builder-step-${step}`} className="flex gap-2 text-control font-medium sm:pt-2">
              <span className="font-mono-num text-[var(--ink-muted)]">{String(i + 1).padStart(2, '0')}</span>
              <span>{labels[step]}<code className="dialog-hint hidden sm:block mt-0.5">{step}</code></span>
            </label>
            <div className="min-w-0 space-y-2">
              <select id={`builder-step-${step}`} className="dialog-input"
                value={custom ? '@custom' : current}
                onChange={e => onSelect(step, e.target.value === '@custom' ? [] : e.target.value)}>
                {methods.map(m => (
                  <option key={m.method_id} value={m.method_id}
                    disabled={disabled(m)}>
                    {methodName(m)}{m.status === 'planned' ? t.plannedSuffix : ''}
                  </option>
                ))}
                {COMPOSABLE_STEPS.has(step) && <option value="@custom">{t.customComposite}</option>}
              </select>
              {custom ? (
                <div className="grid sm:grid-cols-2 gap-x-3 gap-y-1">
                  {methods.filter(m => m.kind === 'atomic').map(m => (
                    <label key={m.method_id} className="method-option" title={m.description}>
                      <input type="checkbox" checked={current.includes(m.method_id)}
                        disabled={!current.includes(m.method_id) && disabled(m)}
                        onChange={e => onSelect(step, e.target.checked
                          ? [...current, m.method_id] : current.filter(id => id !== m.method_id))} />
                      <span>{methodName(m)}
                        <code className="dialog-hint block">{m.method_id}</code>
                        {current.includes(m.method_id) && disabled(m) && (
                          <span className="text-caption text-[var(--status-error-fg)]">{t.incompatibleMethod}</span>
                        )}
                      </span>
                    </label>
                  ))}
                </div>
              ) : (
                <div className="dialog-hint">
                  <code>{current}</code>{components && <span> · {components}</span>}
                  {choice && disabled(choice) && <p className="text-[var(--status-error-fg)]">{t.incompatibleMethod}</p>}
                  {description && <p className="mt-1">{description}</p>}
                </div>
              )}
              {task.backend === 'litellm' && leaves.filter(m => (m.harnesses?.length ?? 0) >= 2).map(m => {
                const key = `${step}.${m.method_id}`
                return (
                  <label key={key} className="flex flex-wrap gap-x-2 gap-y-1 items-center text-caption">
                    <span className="text-[var(--ink-secondary)]">
                      {t.harness}{leaves.length > 1 && ` · ${methodName(m)}`}
                    </span>
                    <select className="dialog-input harness-select" value={overrides[key] || m.default_harness || ''}
                      onChange={e => onHarness(key, e.target.value)}>
                      {m.harnesses?.map(h => <option key={h} value={h}>{h}</option>)}
                    </select>
                  </label>
                )
              })}
            </div>
          </div>
        )
      })}
    </div>
  )
}
