export interface ParameterFieldSpec {
  id: string
  label: string
  group: 'budget' | 'agent' | 'model'
  type: 'number' | 'text'
  min?: number
  max?: number
  step?: number | 'any'
  required: boolean
  placeholder?: string
}

export const PARAMETER_FIELDS: ParameterFieldSpec[] = [
  { id: 'rounds', label: '研究轮数', group: 'budget', type: 'number', min: 1, max: 100, step: 1, required: true },
  { id: 'calls', label: '模型调用上限', group: 'budget', type: 'number', min: 1, max: 10000, step: 1, required: true },
  { id: 'round_calls', label: '单轮调用上限', group: 'budget', type: 'number', min: 1, max: 10000, step: 1, required: true },
  { id: 'proposal_count', label: '每轮候选方案数', group: 'budget', type: 'number', min: 1, max: 10, step: 1, required: true },
  { id: 'max_cost', label: '已知费用上限（USD，空为不限）', group: 'budget', type: 'number', min: 0.01, max: 10000, step: 0.01, required: false, placeholder: '留空不限' },
  { id: 'wall_time_seconds', label: '总运行时间（秒）', group: 'budget', type: 'number', min: 1, max: 604800, step: 1, required: true },

  { id: 'agent_step_limit', label: '子代理调用上限', group: 'agent', type: 'number', min: 1, max: 1000, step: 1, required: true },
  { id: 'agent_timeout', label: '子代理超时（秒）', group: 'agent', type: 'number', min: 1, max: 86400, step: 1, required: true },
  { id: 'command_timeout', label: '训练 / 评测命令超时（秒）', group: 'agent', type: 'number', min: 1, max: 604800, step: 1, required: true },

  { id: 'model_name', label: '模型 ID（provider/model）', group: 'model', type: 'text', required: false, placeholder: '例如 openai/deepseek-v4.1-flash' },
  { id: 'max_tokens', label: '单次输出 Token 上限', group: 'model', type: 'number', min: 1, max: 131072, step: 1, required: true },
  { id: 'temperature', label: 'Temperature（空为不发送）', group: 'model', type: 'number', min: 0, max: 2, step: 'any', required: false, placeholder: '留空使用模型默认' },
  { id: 'model_timeout', label: 'API 请求超时（秒）', group: 'model', type: 'number', min: 1, max: 3600, step: 1, required: true },
]

export const COMPOSABLE_STEPS = new Set([
  'retrieve_knowledge',
  'analyze_result',
  'select_evidence',
  'distill_experience',
  'apply_update',
])

export interface CatalogMethodLike {
  step: string
  method_id: string
  kind?: string
  status?: string
  components?: { method_id: string }[]
  harnesses?: string[]
  default_harness?: string
  adapters_by_protocol?: Record<string, string[]>
}

export interface TaskLike {
  config: string
  backend?: string
  adapter?: string
  defaults?: {
    prior_methods?: Record<string, string | string[]> | null
  }
}

function readObject(text: string): Record<string, unknown> {
  const value: unknown = JSON.parse(text || '{}')
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw new SyntaxError('Expected a JSON object')
  }
  return value as Record<string, unknown>
}

export function selectedLeaves<T extends CatalogMethodLike>(
  step: string,
  methodSelections: Record<string, string | string[]>,
  methodCatalog: T[],
): T[] {
  const raw = methodSelections[step]
  const ids = Array.isArray(raw) ? raw : raw ? [raw] : []
  const rows = methodCatalog.filter((m) => m.step === step)

  function leaves(m: T | undefined): T[] {
    if (!m) return []
    if (m.components && m.components.length > 0) {
      return m.components.flatMap((c) => leaves(rows.find((x) => x.method_id === c.method_id)))
    }
    const found = rows.find((x) => x.method_id === m.method_id)
    return found ? [found] : []
  }

  return ids.flatMap((id) => leaves(rows.find((x) => x.method_id === id)))
}

export function isMethodDisabled(
  method: CatalogMethodLike,
  adapter: string | undefined,
  definitionJson: string,
): boolean {
  let definition: Record<string, unknown> = {}
  try {
    definition = readObject(definitionJson)
  } catch {
    definition = {}
  }
  const sourceMode = typeof definition.source_mode === 'string' ? definition.source_mode : 'legacy'
  const trainingMode =
    typeof definition.training_mode === 'string' ? definition.training_mode : 'task_default'
  const hasInterventions =
    Array.isArray(definition.interventions) && definition.interventions.length > 0
  const protocol = `${sourceMode}/${trainingMode}${hasInterventions ? '/interventions' : ''}`
  const allowedAdapters = method.adapters_by_protocol?.[protocol]
  return method.status !== 'implemented' || !adapter || !allowedAdapters?.includes(adapter)
}

export interface BuildPayloadArgs {
  config: string
  goal: string
  executor: string
  definitionText: string
  researchInputsText: string
  methodSelections: Record<string, string | string[]>
  harnessOverrides: Record<string, string>
  methodCatalog: CatalogMethodLike[]
  tasks: TaskLike[]
  fieldValues: Record<string, string>
  disabledFields?: Set<string>
}

export function buildSetupPayload(args: BuildPayloadArgs): Record<string, unknown> {
  const definition = readObject(args.definitionText)
  const researchInputs = readObject(args.researchInputsText)

  definition.executor = args.executor

  const task = args.tasks.find((t) => t.config === args.config)
  const selections: Record<string, string | string[]>[] = [args.methodSelections]
  const prior = task?.defaults?.prior_methods
  if (prior) {
    selections.push({ ...args.methodSelections, ...prior })
  }

  const harnesses: Record<string, string> = {}
  for (const phase of selections) {
    for (const step of Object.keys(phase)) {
      for (const method of selectedLeaves(step, phase, args.methodCatalog)) {
        const key = `${step}.${method.method_id}`
        if (args.harnessOverrides[key]) {
          harnesses[key] = args.harnessOverrides[key]
        }
      }
    }
  }

  const payload: Record<string, unknown> = {
    config: args.config,
    goal: args.goal,
    methods: args.methodSelections,
    definition,
    research_inputs: researchInputs,
    harnesses,
  }

  for (const spec of PARAMETER_FIELDS) {
    if (args.disabledFields?.has(spec.id)) continue
    if (!(spec.id in args.fieldValues)) continue
    const rawVal = args.fieldValues[spec.id]
    if (spec.type === 'text') {
      payload[spec.id] = rawVal
    } else {
      payload[spec.id] = rawVal === '' ? null : Number(rawVal)
    }
  }

  return payload
}
