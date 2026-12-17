import { useEffect, useMemo, useState } from 'react'
import { AlertCircle, CheckCircle2, ChevronRight, LoaderCircle, Play, ShieldCheck } from 'lucide-react'
import type { MethodCatalogItem, PreflightResponse, TaskTemplate } from '../types'
import { api } from '../lib/api'
import { PARAM_LABEL_I18N, UI_TEXT, metricLabel, type Locale } from '../lib/i18n'
import { PARAMETER_FIELDS, buildSetupPayload } from '../lib/formLogic'
import { MethodSetup } from './MethodSetup'
import { WorkbenchDialog } from './WorkbenchDialog'

interface ExperimentBuilderProps {
  onClose: () => void
  onStarted: (runId: string) => void
  locale: Locale
}

type SetupTab = 'task' | 'methods' | 'budget'

function PreflightSummary({ result, locale }: { result: PreflightResponse; locale: Locale }) {
  const t = UI_TEXT[locale]
  const { schedule, budget, definition } = result
  return (
    <div className="dialog-feedback">
      <div role="status" className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <strong className="inline-flex items-center gap-1.5 text-[var(--status-success-fg)]">
          <CheckCircle2 className="size-4" /> {t.preflightPass}
        </strong>
        {schedule.phases.map(phase => (
          <span key={phase.label}>
            {phase.label === 'main' ? t.mainPhase : phase.label} · {phase.rounds} {t.roundsUnit}
          </span>
        ))}
        {schedule.assigned_methods.length > 0 && <span>{t.assignedPrefix} · {schedule.assigned_methods.length}</span>}
      </div>
      <details className="mt-1 text-caption text-[var(--ink-muted)]">
        <summary className="cursor-pointer">{t.viewPreflightJson}</summary>
        <pre className="mt-2 font-mono-num overflow-x-auto text-[var(--ink-secondary)]">
          {JSON.stringify({ definition, schedule, budget }, null, 2)}
        </pre>
      </details>
    </div>
  )
}

export function ExperimentBuilder({ onClose, onStarted, locale }: ExperimentBuilderProps) {
  const [loading, setLoading] = useState(true)
  const [attempt, setAttempt] = useState(0)
  const [tasks, setTasks] = useState<TaskTemplate[]>([])
  const [methodCatalog, setMethodCatalog] = useState<MethodCatalogItem[]>([])
  const [activeTab, setActiveTab] = useState<SetupTab>('task')

  const [config, setConfig] = useState('')
  const [goal, setGoal] = useState('')
  const [executor, setExecutor] = useState('local')
  const [definitionText, setDefinitionText] = useState('{}')
  const [researchInputsText, setResearchInputsText] = useState('{}')
  const [methodSelections, setMethodSelections] = useState<Record<string, string | string[]>>({})
  const [harnessOverrides, setHarnessOverrides] = useState<Record<string, string>>({})
  const [fieldValues, setFieldValues] = useState<Record<string, string>>({})
  const [showAdvanced, setShowAdvanced] = useState(false)

  const [preflightResult, setPreflightResult] = useState<PreflightResponse | null>(null)
  const [busy, setBusy] = useState<'preflight' | 'launch' | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const t = UI_TEXT[locale]
  const selectedTask = useMemo(
    () => tasks.find((tk) => tk.config === config),
    [tasks, config],
  )

  const disabledFields = useMemo(() => {
    const set = new Set<string>()
    if (selectedTask?.backend === 'fake') {
      set.add('model_name')
      set.add('temperature')
      set.add('model_timeout')
    }
    return set
  }, [selectedTask])

  const applyTemplateDefaults = (task: TaskTemplate) => {
    const d = task.defaults
    setConfig(task.config)
    setGoal(d.goal || '')
    setExecutor(d.executor || 'local')
    setDefinitionText(JSON.stringify(d.definition || {}, null, 2))
    setResearchInputsText(JSON.stringify(d.research_inputs || {}, null, 2))
    setMethodSelections(structuredClone(d.methods || {}))
    setHarnessOverrides({ ...(d.harnesses || {}) })
    setFieldValues({
      rounds: String(d.budget.max_rounds ?? ''),
      calls: String(d.budget.max_calls ?? ''),
      round_calls: String(d.budget.max_calls_per_round ?? ''),
      max_cost: d.budget.max_cost == null ? '' : String(d.budget.max_cost),
      wall_time_seconds: String(d.budget.wall_time_seconds ?? ''),
      proposal_count: String(d.proposal_count ?? ''),
      agent_step_limit: String(d.agent_step_limit ?? ''),
      agent_timeout: String(d.agent_timeout ?? ''),
      command_timeout: String(d.command_timeout ?? ''),
      model_name: d.model.model_name ?? '',
      max_tokens: String(d.model.max_tokens ?? ''),
      temperature: d.model.temperature == null ? '' : String(d.model.temperature),
      model_timeout: String(d.model.timeout_seconds ?? ''),
    })
    setPreflightResult(null)
    setErrorMsg(null)
  }

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    setErrorMsg(null)
    Promise.all([api.tasks(), api.methods()])
      .then(([taskList, catalog]) => {
        if (cancelled) return
        setTasks(taskList)
        setMethodCatalog(catalog)
        const preferred = taskList.find(task => task.adapter === 'tiger') || taskList[0]
        if (preferred && catalog.length) applyTemplateDefaults(preferred)
        else setErrorMsg(t.emptyCatalog)
      })
      .catch(err => {
        if (!cancelled) setErrorMsg(err instanceof Error ? err.message : String(err))
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => { cancelled = true }
  }, [attempt, t.emptyCatalog])

  const invalidate = () => {
    setPreflightResult(null)
    setErrorMsg(null)
  }

  const getPayload = () =>
    buildSetupPayload({
      config,
      goal,
      executor,
      definitionText,
      researchInputsText,
      methodSelections,
      harnessOverrides,
      methodCatalog,
      tasks,
      fieldValues,
      disabledFields,
    })

  const submit = async (action: 'preflight' | 'launch') => {
    if (busy || loading || !selectedTask) return
    invalidate()
    let payload
    try {
      payload = getPayload()
    } catch (err) {
      setActiveTab('task')
      setShowAdvanced(true)
      setErrorMsg(err instanceof SyntaxError ? t.invalidConfig : String(err))
      return
    }
    setBusy(action)
    try {
      if (action === 'preflight') {
        const result = await api.preflight(payload)
        if (result.ok) setPreflightResult(result)
        else setErrorMsg(t.preflightFailed)
      } else {
        const started = await api.start(payload)
        onStarted(started.run)
        onClose()
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(null)
    }
  }

  const tabs = { task: t.tabTask, methods: t.tabMethods, budget: t.tabBudget }
  const placeholders: Record<string, string> = {
    max_cost: t.noLimit, temperature: t.useDefault, model_name: 'provider/model',
  }
  const unavailable = loading || !selectedTask || busy !== null

  return (
    <WorkbenchDialog id="experiment-builder" drawer title={t.builderTitle} locale={locale}
      onClose={onClose} locked={busy === 'launch'}>
      <form className="flex flex-col flex-1 min-h-0" onSubmit={e => { e.preventDefault(); void submit('launch') }}>
        <div className="builder-tabs">
          {(Object.keys(tabs) as SetupTab[]).map(key => (
            <button key={key} type="button" data-panel={key} aria-pressed={key === activeTab}
              disabled={!selectedTask || !!busy} onClick={() => setActiveTab(key)}>
              {tabs[key]}
            </button>
          ))}
        </div>
        <div key={activeTab} className="dialog-content flex-1">
          {loading ? (
            <div className="dialog-placeholder" role="status">
              <LoaderCircle className="size-4 motion-safe:animate-spin" />{t.loadingCatalog}
            </div>
          ) : !selectedTask ? (
            <div className="dialog-placeholder flex-col">
              <p role="alert">{errorMsg}</p>
              <button type="button" className="btn-pill rounded-lg py-2 px-4"
                onClick={() => setAttempt(v => v + 1)}>{t.retry}</button>
            </div>
          ) : (
            <fieldset disabled={!!busy} className="min-w-0">
              {activeTab === 'task' && (
                <div className="space-y-6">
                  <div>
                    <label className="dialog-label" htmlFor="task-template">{t.selectTemplate}</label>
                    <select id="task-template" className="dialog-input" value={config}
                      onChange={e => {
                        const task = tasks.find(item => item.config === e.target.value)
                        if (task) applyTemplateDefaults(task)
                      }}>
                      {tasks.map(task => (
                        <option key={task.config} value={task.config}>
                          {task.label} · {metricLabel(task.metric)}
                        </option>
                      ))}
                    </select>
                    <div className="dialog-hint mt-2 flex flex-wrap justify-between gap-x-3 gap-y-1">
                      <span className="font-mono-num">{selectedTask.config} · {selectedTask.backend}</span>
                      {selectedTask.problem
                        ? <span className="text-[var(--status-running-fg)]">{selectedTask.problem}</span>
                        : <span>{selectedTask.prepare_on_run ? t.templateAutoPrepare : t.templateReady}</span>}
                    </div>
                  </div>
                  <label className="block">
                    <span className="dialog-label">{t.goalLabel}</span>
                    <textarea id="research-goal" value={goal} maxLength={4000} rows={4}
                      onChange={e => { setGoal(e.target.value); invalidate() }}
                      placeholder={t.goalPlaceholder} className="dialog-input" />
                  </label>
                  <fieldset className="min-w-0">
                    <legend className="dialog-label">{t.executorLabel}</legend>
                    <div className="grid sm:grid-cols-2 gap-2.5">
                      {[
                        { value: 'local', title: t.execLocalTitle, desc: t.execLocalDesc },
                        { value: 'docker', title: t.execDockerTitle,
                          desc: ['rankmixer', 'onetrans'].includes(selectedTask.adapter)
                            ? t.execDockerWindows : t.execDockerDesc },
                      ].map(opt => (
                        <label key={opt.value} className="executor-choice">
                          <input type="radio" name="executor" value={opt.value} checked={executor === opt.value}
                            onChange={() => { setExecutor(opt.value); invalidate() }} />
                          <span>
                            <strong className="text-control font-semibold">{opt.title}</strong>
                            <span className="dialog-hint block mt-0.5">{opt.desc}</span>
                          </span>
                        </label>
                      ))}
                    </div>
                  </fieldset>
                  <div className="border-t border-[var(--border-hairline)] pt-3">
                    <button type="button" className="btn-quiet -ml-2 p-2 rounded-lg flex items-center gap-1.5 font-medium"
                      aria-expanded={showAdvanced} onClick={() => setShowAdvanced(v => !v)}>
                      <ChevronRight className={`size-4 ${showAdvanced ? 'rotate-90' : ''}`} />{t.advancedToggle}
                    </button>
                    {showAdvanced && (
                      <div className="space-y-4 mt-3">
                        {[{ title: t.definitionJson, value: definitionText, set: setDefinitionText, rows: 7 },
                          { title: t.researchInputsJson, value: researchInputsText, set: setResearchInputsText, rows: 4 },
                        ].map(field => (
                          <label key={field.title} className="block">
                            <span className="dialog-label">{field.title}</span>
                            <textarea className="dialog-input font-mono-num" rows={field.rows} spellCheck={false}
                              value={field.value} onChange={e => { field.set(e.target.value); invalidate() }} />
                          </label>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}
              {activeTab === 'methods' && (
                <MethodSetup task={selectedTask} catalog={methodCatalog} locale={locale}
                  definition={definitionText} selections={methodSelections} overrides={harnessOverrides}
                  onSelect={(step, value) => {
                    setMethodSelections(prev => ({ ...prev, [step]: value }))
                    invalidate()
                  }}
                  onHarness={(key, value) => {
                    setHarnessOverrides(prev => ({ ...prev, [key]: value }))
                    invalidate()
                  }} />
              )}
              {activeTab === 'budget' && (
                <div className="space-y-6">
                  {([['budget', t.groupBudget], ['agent', t.groupAgent], ['model', t.groupModel]] as const)
                    .map(([key, title]) => (
                      <section key={key} className="budget-group">
                        <h3 className="text-section font-semibold mb-3">{title}</h3>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                          {PARAMETER_FIELDS.filter(spec => spec.group === key).map(spec => (
                            <label key={spec.id} className={`flex flex-col justify-between min-w-0 ${spec.id === 'model_name' ? 'sm:col-span-2' : ''}`}>
                              <span className="dialog-label">{PARAM_LABEL_I18N[locale][spec.id] || spec.label}</span>
                              <input className="dialog-input font-mono-num" type={spec.type} name={spec.id}
                                value={fieldValues[spec.id] ?? ''} min={spec.min} max={spec.max}
                                step={spec.step} required={spec.required} disabled={disabledFields.has(spec.id)}
                                placeholder={placeholders[spec.id]}
                                onChange={e => {
                                  const value = e.target.value
                                  setFieldValues(prev => ({ ...prev, [spec.id]: value }))
                                  invalidate()
                                }} />
                            </label>
                          ))}
                        </div>
                      </section>
                    ))}
                </div>
              )}
            </fieldset>
          )}
        </div>
        <footer className="builder-footer">
          {preflightResult && <PreflightSummary result={preflightResult} locale={locale} />}
          {selectedTask && errorMsg && (
            <div role="alert" className="dialog-feedback flex items-start gap-2 text-[var(--status-error-fg)]">
              <AlertCircle className="size-4 shrink-0 mt-0.5" />{errorMsg}
            </div>
          )}
          <div className="flex flex-wrap items-center justify-between gap-3">
            {selectedTask && (
              <div className="dialog-hint min-w-0">
                <span className="block font-medium text-control text-[var(--ink-primary)]">{selectedTask.label}</span>
                {fieldValues.rounds || '—'} {t.roundsUnit} · {t.modelCalls} ≤ {fieldValues.calls || '—'}
              </div>
            )}
            <div className="flex flex-wrap gap-2 ml-auto">
              <button type="button" id="preflight" className="btn-pill" disabled={unavailable}
                onClick={() => void submit('preflight')}>
                {busy === 'preflight' ? <LoaderCircle className="size-4 motion-safe:animate-spin" /> : <ShieldCheck className="size-4" />}
                {busy === 'preflight' ? t.preflighting : t.preflightBtn}
              </button>
              <button type="submit" id="launch-run" className="btn-hot" disabled={unavailable}>
                {busy === 'launch' ? <LoaderCircle className="size-4 motion-safe:animate-spin" /> : <Play className="size-3.5 fill-current" />}
                {busy === 'launch' ? t.launching : t.launchBtn}
              </button>
            </div>
          </div>
        </footer>
      </form>
    </WorkbenchDialog>
  )
}
