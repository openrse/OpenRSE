import type { WorkflowSnapshot } from '../types'

type Fields = Record<string, unknown>

export interface OutputSection {
  key: string
  fields: Fields
  collapsed: boolean
}

export function isPlainObject(v: unknown): v is Record<string, unknown> {
  return typeof v === 'object' && v !== null && !Array.isArray(v)
}

export function isEmptyValue(v: unknown): boolean {
  if (v === null || v === undefined || v === '') return true
  if (Array.isArray(v)) return v.length === 0
  if (isPlainObject(v)) return Object.values(v).every(isEmptyValue)
  return false
}

// Work on shallow copies only. The original snapshot is also used for raw JSON and copying.
function take(source: Fields, keys: string[]): Fields {
  const fields: Fields = {}
  for (const key of keys) {
    if (!Object.hasOwn(source, key)) continue
    if (!isEmptyValue(source[key])) fields[key] = source[key]
    delete source[key]
  }
  return fields
}

export function stepOutputSections({ detail, run, timing, number }: WorkflowSnapshot): OutputSection[] {
  const activeTraining = detail.node === 'run_training' && timing?.step?.name === detail.node &&
    Number(timing.step.round_id) === number && timing.training
  if (!isPlainObject(detail.output) && !(activeTraining && isEmptyValue(detail.output))) return []
  const rest = isPlainObject(detail.output) ? { ...detail.output } : {}
  const sections: OutputSection[] = []
  const show = (key: string, fields: Fields, collapsed = false) => {
    if (!isEmptyValue(fields)) sections.push({ key, fields, collapsed })
  }
  const group = (key: string, fields: string[], collapsed = false) =>
    show(key, take(rest, fields), collapsed)
  const single = (key: string, collapsed = false) => group(key, [key], collapsed)

  single('error')
  switch (detail.node) {
    case 'resolve_scope':
      group('researchScope', ['task_id', 'exploration_mode'])
      single('constraints')
      break
    case 'retrieve_knowledge':
      single('diagnostics')
      single('memories')
      single('sources', true)
      break
    case 'generate_proposals':
      single('proposals')
      break
    case 'select_proposal': {
      const input = isPlainObject(detail.input) ? detail.input : {}
      const proposals = Array.isArray(input.proposals) ? input.proposals.filter(isPlainObject) : []
      const selected = proposals.find(p => p.proposal_id === rest.proposal_id)
      const choice = take(rest, ['proposal_id', 'hypothesis'])
      if (selected && choice.proposal_id && !choice.hypothesis && selected.hypothesis) {
        choice.hypothesis = selected.hypothesis
      }
      show('selectedProposal', { ...choice, ...take(rest, ['rationale']) })
      group('probe_evidence', ['probe_experiment_id', 'probe_evidence', 'probe_code_version'], true)
      if (selected && choice.proposal_id && proposals.length > 1) {
        show('otherProposals', { otherProposals: proposals.filter(p => p !== selected) }, true)
      }
      break
    }
    case 'build_plan':
      single('implementation_task')
      single('changes')
      single('execution')
      single('checks')
      single('observations', true)
      break
    case 'analyze_repository': {
      const data = isPlainObject(rest.data) ? { ...rest.data } : {}
      const result = isPlainObject(data.result) ? { ...data.result } : {}
      const assessment = take(result, ['decision', 'blockers', 'required_plan_changes', 'summary'])
      if (isPlainObject(data.result)) data.result = result
      if (assessment.summary === rest.summary) delete rest.summary
      show('assessment', assessment)
      single('summary', !!assessment.summary)
      show('files', take(data, ['files']))
      if (isPlainObject(rest.data)) rest.data = data
      break
    }
    case 'implement_and_check':
      group('implementation', ['checks_passed', 'attempts', 'files', 'changes'])
      single('intent_checks')
      group('executionRecord', ['check_log', 'code_version'], true)
      break
    case 'run_training':
      show('training', {
        ...(activeTraining || {}),
        ...take(rest, ['status', 'progress', 'completed_epochs', 'max_epochs', 'duration_seconds', 'resources']),
      })
      single('mechanism_checks')
      single('log')
      break
    case 'evaluate': {
      // Evaluation outputs can be a flat metric dictionary or a nested metrics field.
      const source = isPlainObject(rest.metrics) ? { ...rest.metrics } : rest
      const numeric = Object.keys(source).filter(key => typeof source[key] === 'number')
      show('metrics', take(source, [run.metric, ...numeric]))
      if (source !== rest) rest.metrics = source
      break
    }
    case 'analyze_result':
      group('analysis', ['hypothesis_verdict', 'checks_passed', 'metric_delta', 'summary'])
      single('feedback')
      break
    case 'select_evidence': {
      if (isPlainObject(rest.result)) {
        const result = { ...rest.result }
        show('result', take(result, ['experiment_id', 'status', 'disposition', 'checks_passed', 'metrics']))
        rest.result = result
      }
      single('result_feedback')
      single('process', true)
      break
    }
    case 'distill_experience':
      single('insights')
      single('memories')
      break
    case 'apply_update':
      single('updates')
      group('memoryState', ['before_version', 'after_version', 'memory_ids'])
      break
  }

  // Unrecognized providers keep the general renderer. Never hide an entire new output.
  if (sections.length) show('moreFields', rest, true)
  return sections
}
