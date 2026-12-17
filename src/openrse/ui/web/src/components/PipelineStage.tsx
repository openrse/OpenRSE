import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useMediaQuery } from '../lib/useMediaQuery'
import { Square, Zap } from 'lucide-react'
import type { PhaseSpec, RunStatus } from '../types'
import { DEFAULT_PHASES, formatDelta } from '../lib/constants'
import { PHASE_I18N, STATUS_I18N, STEP_I18N, UI_TEXT, type Locale } from '../lib/i18n'

interface PipelineStageProps {
  phases: PhaseSpec[]
  statuses: Record<string, RunStatus>
  selectedNode: string
  onSelectNode: (nodeId: string) => void
  rounds: number[]
  currentRound: number
  onSelectRound: (round: number) => void
  canStop: boolean
  onStop: () => void
  stopping: boolean
  locale: Locale
  darkMode: boolean
  roundScore: number | null
  direction: string
  baseline?: number | null
}

/**
 * Pure native SVG vector glyphs (24x24 centered at 0,0 via translate(-12,-12))
 * Ensures crisp vector rendering in all browsers & direct SVG export for LaTeX papers!
 */
function StepVectorGlyph({ stepId, color }: { stepId: string; color: string }) {
  const common = {
    fill: 'none',
    stroke: color,
    strokeWidth: 1.85,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
  }
  switch (stepId) {
    case 'resolve_scope':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <circle cx="12" cy="12" r="9.5" />
          <polygon points="15.8 8.2 13.5 13.5 8.2 15.8 10.5 10.5 15.8 8.2" />
        </g>
      )
    case 'retrieve_knowledge':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M2.5 5.5A3.5 3.5 0 0 1 6 2h5v18H6a3.5 3.5 0 0 0-3.5 2z" />
          <path d="M21.5 5.5A3.5 3.5 0 0 0 18 2h-5v18h5a3.5 3.5 0 0 1 3.5 2z" />
        </g>
      )
    case 'generate_proposals':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M9 18h6" />
          <path d="M10 21.5h4" />
          <path d="M15 14c.4-1.2 1-2 1.8-2.9A6 6 0 1 0 7.2 11c.8.9 1.4 1.7 1.8 3" />
        </g>
      )
    case 'select_proposal':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <circle cx="12" cy="12" r="9" />
          <circle cx="12" cy="12" r="3.2" />
          <line x1="12" y1="2" x2="12" y2="5.5" />
          <line x1="12" y1="18.5" x2="12" y2="22" />
          <line x1="2" y1="12" x2="5.5" y2="12" />
          <line x1="18.5" y1="12" x2="22" y2="12" />
        </g>
      )
    case 'build_plan':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21" />
          <line x1="9" y1="3" x2="9" y2="18" />
          <line x1="15" y1="6" x2="15" y2="21" />
        </g>
      )
    case 'analyze_repository':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M3 6.5a2 2 0 0 1 2-2h4l2 2.2h8a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" />
          <circle cx="12.5" cy="13" r="2.6" />
          <line x1="14.5" y1="15" x2="16.8" y2="17.2" />
        </g>
      )
    case 'implement_and_check':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <polyline points="16.5 17.5 21.5 12 16.5 6.5" />
          <polyline points="7.5 6.5 2.5 12 7.5 17.5" />
          <line x1="13.8" y1="4.5" x2="10.2" y2="19.5" />
        </g>
      )
    case 'run_training':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M12 2.5c1.5 3.2 4.5 5.2 4.5 9.2a4.5 4.5 0 0 1-9 0c0-2.2 1.1-4 2.4-5.4.2 1.8 1.2 2.8 2.1 3.2-.3-2.4.1-4.8 0-7z" />
        </g>
      )
    case 'evaluate':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M4.2 17.5a9 9 0 1 1 15.6 0" />
          <line x1="12" y1="13" x2="15.8" y2="8.8" />
          <circle cx="12" cy="13.5" r="1.4" />
        </g>
      )
    case 'analyze_result':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <line x1="5" y1="20" x2="19" y2="20" />
          <path d="M9 16h6" />
          <path d="M10.5 4h3v7.5h-3z" />
          <path d="M13.5 8.5a4.5 4.5 0 0 1 2 8" />
        </g>
      )
    case 'select_evidence':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <line x1="12" y1="3" x2="12" y2="20" />
          <line x1="5" y1="6.5" x2="19" y2="6.5" />
          <path d="M5 6.5 2.5 13h5z" />
          <path d="M19 6.5 16.5 13h5z" />
          <line x1="8" y1="20" x2="16" y2="20" />
        </g>
      )
    case 'distill_experience':
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z" />
          <path d="M18.5 16.5l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8z" />
        </g>
      )
    default:
      return (
        <g transform="translate(-9.5, -9.5) scale(0.79)" {...common}>
          <path d="M20 11a8 8 0 0 0-14.3-4.8L3.5 8.5" />
          <polyline points="3.5 4 3.5 8.5 8 8.5" />
          <path d="M4 13a8 8 0 0 0 14.3 4.8l2.2-2.3" />
          <polyline points="20.5 20 20.5 15.5 16 15.5" />
        </g>
      )
  }
}

/** Short 1-2 word visual labels under each circular node to keep canvas uncluttered */
const SHORT_NODE_LABELS: Record<Locale, Record<string, string>> = {
  en: {
    resolve_scope: 'Scope',
    retrieve_knowledge: 'Knowledge',
    generate_proposals: 'Proposals',
    select_proposal: 'Select',
    build_plan: 'Plan',
    analyze_repository: 'Repo',
    implement_and_check: 'Implement',
    run_training: 'Train',
    evaluate: 'Evaluate',
    analyze_result: 'Analyze',
    select_evidence: 'Evidence',
    distill_experience: 'Distill',
    apply_update: 'Update',
  },
  zh: {
    resolve_scope: '范围',
    retrieve_knowledge: '知识',
    generate_proposals: '提案',
    select_proposal: '筛选',
    build_plan: '计划',
    analyze_repository: '仓库',
    implement_and_check: '实现',
    run_training: '训练',
    evaluate: '评测',
    analyze_result: '分析',
    select_evidence: '反馈',
    distill_experience: '经验',
    apply_update: '更新',
  },
}

interface ThermalTheme {
  id: 'blazing' | 'warm' | 'neutral' | 'cool' | 'cold'
  primary: string
  secondary: string
  pillBg: string
  labelEn: string
  labelZh: string
}

/**
 * Curated editorial thermal ramp harmonized with OpenRSE's Fox Vermilion (#D1582C)
 * and Botanical Spruce (#0F5C48), with distinct tuned values for Day (Light) and Night (Dark).
 */
function computeThermalTheme(
  scoreVal: number | null,
  currentRound: number,
  direction: string,
  baseline: number | null | undefined,
  darkMode: boolean,
): { theme: ThermalTheme; deltaText: string | null } {
  const deltaObj = currentRound === 0 ? null : formatDelta(scoreVal, baseline, direction)

  if (
    currentRound === 0 ||
    typeof scoreVal !== 'number' ||
    typeof baseline !== 'number' ||
    !Number.isFinite(scoreVal) ||
    !Number.isFinite(baseline)
  ) {
    return {
      theme: darkMode
        ? {
            id: 'neutral',
            primary: '#2ec498',
            secondary: '#189e78',
            pillBg: 'rgba(46, 196, 152, 0.14)',
            labelEn: 'Baseline',
            labelZh: '基线',
          }
        : {
            id: 'neutral',
            primary: '#0f6b54',
            secondary: '#1b8a6d',
            pillBg: 'rgba(15, 107, 84, 0.1)',
            labelEn: 'Baseline',
            labelZh: '基线',
          },
      deltaText: deltaObj?.text || null,
    }
  }

  const rawDiff = scoreVal - baseline
  const signedGain = direction === 'min' ? -rawDiff : rawDiff
  const relGain = Math.abs(baseline) > 1e-9 ? signedGain / Math.abs(baseline) : signedGain

  // Strong breakthrough gain -> OpenRSE Fox Vermilion / Coral-Red
  if (relGain >= 0.035 || signedGain >= 0.02) {
    return {
      theme: darkMode
        ? {
            id: 'blazing',
            primary: '#f96846',
            secondary: '#fb923c',
            pillBg: 'rgba(249, 104, 70, 0.16)',
            labelEn: 'Strong Gain',
            labelZh: '显著提升',
          }
        : {
            id: 'blazing',
            primary: '#bd401d',
            secondary: '#ea7535',
            pillBg: 'rgba(212, 71, 38, 0.11)',
            labelEn: 'Strong Gain',
            labelZh: '显著提升',
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Moderate positive lift -> Warm Amber / Ochre
  if (signedGain > 1e-9) {
    return {
      theme: darkMode
        ? {
            id: 'warm',
            primary: '#f5a524',
            secondary: '#f97343',
            pillBg: 'rgba(245, 165, 36, 0.15)',
            labelEn: 'Improved',
            labelZh: '正向提升',
          }
        : {
            id: 'warm',
            primary: '#ad5c0a',
            secondary: '#e08b22',
            pillBg: 'rgba(201, 113, 12, 0.1)',
            labelEn: 'Improved',
            labelZh: '正向提升',
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Parity -> Spruce Jade
  if (Math.abs(signedGain) <= 1e-9) {
    return {
      theme: darkMode
        ? {
            id: 'neutral',
            primary: '#2ec498',
            secondary: '#189e78',
            pillBg: 'rgba(46, 196, 152, 0.14)',
            labelEn: 'Parity',
            labelZh: '持平',
          }
        : {
            id: 'neutral',
            primary: '#0f6b54',
            secondary: '#1b8a6d',
            pillBg: 'rgba(15, 107, 84, 0.1)',
            labelEn: 'Parity',
            labelZh: '持平',
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Slight drop -> Muted Cerulean
  if (relGain > -0.03) {
    return {
      theme: darkMode
        ? {
            id: 'cool',
            primary: '#4da8e8',
            secondary: '#6b93f2',
            pillBg: 'rgba(77, 168, 232, 0.14)',
            labelEn: 'Slight Drop',
            labelZh: '小幅回落',
          }
        : {
            id: 'cool',
            primary: '#2570ad',
            secondary: '#4489c4',
            pillBg: 'rgba(37, 112, 173, 0.1)',
            labelEn: 'Slight Drop',
            labelZh: '小幅回落',
          },
      deltaText: deltaObj?.text || null,
    }
  }

  // Larger drop -> Nordic Slate-Indigo
  return {
    theme: darkMode
      ? {
          id: 'cold',
          primary: '#86a2ff',
          secondary: '#4da8e8',
          pillBg: 'rgba(134, 162, 255, 0.15)',
          labelEn: 'Regression',
          labelZh: '效果下降',
        }
      : {
          id: 'cold',
          primary: '#3555b8',
          secondary: '#4e6ed1',
          pillBg: 'rgba(53, 85, 184, 0.1)',
          labelEn: 'Regression',
          labelZh: '效果下降',
        },
    deltaText: deltaObj?.text || null,
  }
}

export function PipelineStage({
  phases,
  statuses,
  selectedNode,
  onSelectNode,
  rounds,
  currentRound,
  onSelectRound,
  canStop,
  onStop,
  stopping,
  locale,
  darkMode,
  roundScore,
  direction,
  baseline,
}: PipelineStageProps) {
  const [hoveredNode, setHoveredNode] = useState<string | null>(null)
  const reducedMotion = useMediaQuery('(prefers-reduced-motion: reduce)')
  const viewportRef = useRef<HTMLDivElement>(null)
  const phaseList = phases.length > 0 ? phases : DEFAULT_PHASES
  const t = UI_TEXT[locale]
  const phaseLabels = PHASE_I18N[locale]
  const fullStepLabels = STEP_I18N[locale]
  const shortLabels = SHORT_NODE_LABELS[locale]
  const statusLabels = STATUS_I18N[locale]

  const { theme, deltaText } = computeThermalTheme(roundScore, currentRound, direction, baseline, darkMode)

  // Calm Botanical Spruce used for pre-evaluation steps (1-8)
  const spruce = darkMode
    ? {
        primary: '#2ec498',
        secondary: '#189e78',
        pillBg: 'rgba(46, 196, 152, 0.14)',
      }
    : {
        primary: '#0f6b54',
        secondary: '#1b8a6d',
        pillBg: 'rgba(15, 107, 84, 0.1)',
      }

  const surface = darkMode
    ? {
        canvasBg: 'var(--bg-surface-solid)',
        dotColor: 'rgba(182, 194, 208, 0.075)',
        chamberBg: 'rgba(231, 237, 245, 0.018)',
        chamberBgLit: 'rgba(231, 237, 245, 0.035)',
        phaseNums: ['#92b5f3', '#68d3b5', '#f4ac79'],
        phaseTitle: 'var(--ink-primary)',
        phaseTitleMuted: 'var(--ink-secondary)',
        dormantWire: '#626f80',
        dormantNodeFill: 'var(--bg-subtle)',
        dormantNodeStroke: '#6b7788',
        dormantIcon: 'var(--ink-muted)',
        litNodeFill: 'var(--bg-surface-solid)',
        failedNodeFill: '#2f1718',
        failedColor: '#f27d70',
        runningNodeFill: '#2d2113',
        runningColor: '#f6b756',
        nodeLabel: 'var(--ink-primary)',
        nodeLabelMuted: 'var(--ink-muted)',
        selectedRing: 'var(--ink-primary)',
        badgeTextLit: 'var(--bg-canvas)',
        badgeBgDormant: 'var(--bg-hover)',
        badgeTextDormant: 'var(--ink-secondary)',
        legendGrad:
          'linear-gradient(90deg, #86a2ff 0%, #4da8e8 26%, #48c796 50%, #f6b756 76%, #f06434 100%)',
      }
    : {
        canvasBg:
          'radial-gradient(ellipse 65% 84% at 50% 50%, #fffcf8 14%, rgba(255, 252, 248, 0.72) 58%, transparent 100%), linear-gradient(105deg, #fbfdf9 0%, #ffffff 48%, #fffaf5 100%)',
        dotColor: 'rgba(140, 104, 76, 0.10)',
        chamberBg: 'rgba(255, 255, 255, 0.84)',
        chamberBgLit: '#ffffff',
        phaseNums: ['#4168aa', '#23785f', '#ac582b'],
        phaseTitle: '#422e30',
        phaseTitleMuted: '#786560',
        dormantWire: '#ddd1c8',
        dormantNodeFill: '#faf6f1',
        dormantNodeStroke: '#d9cbc1',
        dormantIcon: '#8c7770',
        litNodeFill: '#ffffff',
        failedNodeFill: '#fff0ec',
        failedColor: '#c94235',
        runningNodeFill: '#fff6eb',
        runningColor: '#cf6f17',
        nodeLabel: '#422e30',
        nodeLabelMuted: 'var(--ink-muted)',
        selectedRing: '#422e30',
        badgeTextLit: '#ffffff',
        badgeBgDormant: '#efe7e0',
        badgeTextDormant: 'var(--ink-muted)',
        legendGrad:
          'linear-gradient(90deg, #3555b8 0%, #2570ad 26%, #206c52 50%, #cf6f17 76%, #cf4e1d 100%)',
      }

  // Use the outcome color only when the evaluation has completed.
  const evalCompleted =
    statuses['evaluate'] === 'success' || statuses['evaluate'] === 'completed'
  const activeChainPrimary = evalCompleted ? theme.primary : spruce.primary
  const activeChainPillBg = evalCompleted ? theme.pillBg : spruce.pillBg
  const activeChainGrad = evalCompleted ? 'url(#chainGrad)' : 'url(#spruceGrad)'

  // Keep a clear lane for the feedback path below the lower row of labels.
  const layout = useMemo(() => {
    const flatNodes: {
      id: string
      fallbackName: string
      phaseIdx: number
      globalIdx: number
      x: number
      y: number
    }[] = []

    const chambers = [
      { x: 10, y: 10, w: 382, h: 236 },
      { x: 408, y: 10, w: 382, h: 236 },
      { x: 806, y: 10, w: 244, h: 236 },
    ]

    const upperY = 102
    const lowerY = 171

    let idx = 0
    phaseList.forEach((phase, pIdx) => {
      const box = chambers[pIdx] || chambers[2]
      const count = phase.nodes.length
      const padX = 48
      const usableW = box.w - padX * 2
      phase.nodes.forEach(([id, name], localIdx) => {
        const x =
          count === 1
            ? box.x + box.w / 2
            : box.x + padX + (localIdx / (count - 1)) * usableW
        const y = localIdx % 2 === 0 ? upperY : lowerY
        flatNodes.push({
          id,
          fallbackName: name,
          phaseIdx: pIdx,
          globalIdx: idx,
          x,
          y,
        })
        idx += 1
      })
    })

    const first = flatNodes[0]
    const last = flatNodes[flatNodes.length - 1]
    const feedback = flatNodes.length !== 13 ? null : [
      `M ${last.x} ${last.y + 21}`,
      `C ${last.x} 227, ${last.x - 16} 231, ${last.x - 146} 231`,
      `H ${first.x + 146}`,
      `C ${first.x + 16} 231, ${first.x} 227, ${first.x} ${first.y + 21}`,
    ].join(' ')
    return { flatNodes, chambers, feedback, upperY }
  }, [phaseList])

  // Only pan the diagram. Scrolling the page would displace the inspector.
  useLayoutEffect(() => {
    const viewport = viewportRef.current!
    const revealStep = () => {
      if (viewport.scrollWidth <= viewport.clientWidth) return
      const step = viewport.querySelector('.pipeline-step[aria-pressed="true"]')
      if (!step) return
      const box = viewport.getBoundingClientRect()
      const node = step.getBoundingClientRect()
      if (!box.width || (node.left >= box.left && node.right <= box.right)) return
      const offset = (node.left + node.right - box.left - box.right) / 2
      viewport.scrollLeft += offset * viewport.clientWidth / box.width
    }
    revealStep()
    if (typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver(revealStep)
    observer.observe(viewport)
    return () => observer.disconnect()
  }, [selectedNode])

  useEffect(() => {
    const moveStep = (event: KeyboardEvent) => {
      if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
      if (document.querySelector('dialog[open]')) return
      const target = event.target
      const steps = viewportRef.current?.querySelectorAll<SVGGElement>('.pipeline-step')
      if (!steps?.length) return
      // Tab can focus a node without selecting it. Move from that node when focused.
      const fromFocus = target !== window && target !== document.body && target !== document.documentElement
      const index = fromFocus
        ? Array.from(steps).findIndex(step => step === target)
        : layout.flatNodes.findIndex(node => node.id === selectedNode)
      if (index < 0) return
      event.preventDefault()
      const next = (index + (event.key === 'ArrowRight' ? 1 : -1) + steps.length) % steps.length
      if (fromFocus) steps[next].focus({ preventScroll: true })
      onSelectNode(layout.flatNodes[next].id)
    }
    window.addEventListener('keydown', moveStep)
    return () => window.removeEventListener('keydown', moveStep)
  }, [layout, selectedNode, onSelectNode])

  const litCount = layout.flatNodes.filter((n) =>
    ['success', 'completed'].includes(statuses[n.id] || ''),
  ).length
  const allLit = litCount === layout.flatNodes.length && layout.flatNodes.length > 0

  return (
    <section
      className="surface-card rounded-2xl overflow-hidden relative select-none"
      style={{
        background: surface.canvasBg,
        borderColor: 'var(--border-hairline)',
      }}
    >
      {/* Clean Neutral Hero Header */}
      <div
        className="px-4 sm:px-5 py-3 border-b flex flex-wrap items-center justify-between gap-3"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex flex-wrap items-center gap-2.5">
          <Zap
            className="w-4 h-4"
            style={{
              color: 'var(--accent)',
            }}
          />
          <h2
            className="font-display text-section font-semibold tracking-tight"
            style={{ color: 'var(--ink-primary)' }}
          >
            {t.pipelineTitle}
          </h2>

          <span
            className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-caption font-mono-num font-semibold border"
            style={{
              backgroundColor: 'var(--bg-subtle)',
              borderColor: 'var(--border-hairline)',
              color: 'var(--ink-secondary)',
            }}
          >
            {litCount}/{layout.flatNodes.length}
          </span>

          {deltaText && (
            <span
              className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-caption font-mono-num font-medium border"
              style={{
                backgroundColor: 'var(--bg-subtle)',
                borderColor: 'var(--border-hairline)',
                color: 'var(--ink-secondary)',
              }}
            >
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: theme.primary }}
              />
              <span>
                {deltaText} · {locale === 'en' ? theme.labelEn : theme.labelZh}
              </span>
            </span>
          )}
        </div>

        <div className="flex min-w-0 max-w-full items-center gap-2">
          {/* .evo-tools style recessed round switcher from openrse.github.io */}
          <div
            className="inline-flex min-w-0 overflow-x-auto items-center p-[3px] gap-0.5 rounded-[10px]"
            style={{
              backgroundColor: darkMode ? 'var(--bg-hover)' : '#f5efe9',
            }}
            role="tablist"
            aria-label={locale === 'en' ? 'Select round' : '选择轮次'}
          >
            {rounds.map((r, index) => {
              const active = r === currentRound
              return (
                <button
                  key={r}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  tabIndex={active ? 0 : -1}
                  onKeyDown={(event) => {
                    if (event.altKey || event.metaKey || event.ctrlKey || event.shiftKey) return
                    let next: number
                    switch (event.key) {
                      case 'ArrowRight': next = (index + 1) % rounds.length; break
                      case 'ArrowLeft': next = (index + rounds.length - 1) % rounds.length; break
                      case 'Home': next = 0; break
                      case 'End': next = rounds.length - 1; break
                      default: return
                    }
                    event.preventDefault()
                    event.stopPropagation()
                    event.currentTarget.parentElement?.querySelectorAll('button')[next]?.focus()
                    onSelectRound(rounds[next])
                  }}
                  onClick={() => onSelectRound(r)}
                  className="px-2.5 py-1 text-caption font-mono-num rounded-[7px] transition-colors cursor-pointer"
                  style={{
                    backgroundColor: active ? 'var(--bg-surface-solid)' : 'transparent',
                    color: active ? 'var(--rust)' : 'var(--ink-secondary)',
                    fontWeight: active ? 650 : 520,
                    boxShadow: active ? '0 1px 4px rgba(98, 64, 50, 0.16)' : 'none',
                  }}
                >
                  {r === 0 ? t.baseTab : `R${r}`}
                </button>
              )
            })}
          </div>

          {canStop && (
            <button
              type="button"
              onClick={onStop}
              disabled={stopping}
              className="inline-flex shrink-0 items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-caption font-medium transition-colors cursor-pointer disabled:opacity-50"
              style={{
                color: 'var(--status-error-fg)',
                backgroundColor: 'var(--status-error-bg)',
                borderColor: 'var(--status-error-border)',
              }}
            >
              <Square className="w-3 h-3 fill-current" />
              {stopping ? t.stopping : t.stopRun}
            </button>
          )}
        </div>
      </div>

      {/* Keep labels readable on phones and pan inside the graph. */}
      <div ref={viewportRef} className="@container relative px-2 sm:px-4 pt-2 pb-1 overflow-x-auto">
        <svg
          viewBox="0 0 1060 258"
          className="w-full min-w-[840px] sm:min-w-[600px] h-auto block"
          role="group"
          aria-label={t.pipelineTitle}
        >
          <defs>
            {surface.phaseNums.map((color, index) => (
              <linearGradient key={index} id={`phaseWash${index}`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor={color} stopOpacity={darkMode ? 0.095 : 0.075} />
                <stop offset="100%" stopColor={color} stopOpacity={darkMode ? 0.025 : 0.018} />
              </linearGradient>
            ))}
            <pattern id="constellationDots" width="15" height="15" patternUnits="userSpaceOnUse">
              <circle cx="1.2" cy="1.2" r="0.85" fill={surface.dotColor} />
            </pattern>

            <linearGradient id="spruceGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={spruce.secondary} />
              <stop offset="50%" stopColor={spruce.primary} />
              <stop offset="100%" stopColor={spruce.secondary} />
            </linearGradient>

            <linearGradient id="chainGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={theme.secondary} />
              <stop offset="50%" stopColor={theme.primary} />
              <stop offset="100%" stopColor={theme.secondary} />
            </linearGradient>

            <linearGradient id="runningGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor={spruce.primary} />
              <stop offset="100%" stopColor={surface.runningColor} />
            </linearGradient>
          </defs>

          <rect x="0" y="0" width="1060" height="258" fill="url(#constellationDots)" />

          {/* Phase tints identify the modules. The path color encodes the result. */}
          {layout.chambers.map((box, pIdx) => {
            const pNodes = layout.flatNodes.filter((n) => n.phaseIdx === pIdx)
            const pLit = pNodes.filter((n) =>
              ['success', 'completed'].includes(statuses[n.id] || ''),
            ).length
            const pComplete = pLit === pNodes.length && pNodes.length > 0
            const phaseColor = surface.phaseNums[pIdx]
            const pLabel = phaseLabels[pIdx]
            const fullTitle = pLabel ? pLabel.label.toUpperCase() : `0${pIdx + 1}`
            const [numPart, ...restParts] = fullTitle.split(' ')
            const namePart = restParts.join(' ')

            return (
              <g key={pIdx}>
                <rect
                  x={box.x} y={box.y} width={box.w} height={box.h} rx="13"
                  fill={pComplete ? surface.chamberBgLit : surface.chamberBg}
                />
                <rect
                  x={box.x} y={box.y} width={box.w} height={box.h} rx="13"
                  fill={`url(#phaseWash${pIdx})`}
                  stroke={phaseColor} strokeOpacity={darkMode ? 0.24 : 0.18}
                />
                <rect
                  x={box.x + 14} y={box.y + 12} width="26" height="19" rx="5"
                  fill={phaseColor} fillOpacity={darkMode ? 0.15 : 0.10}
                />
                <text
                  x={box.x + 27} y={box.y + 25.5} textAnchor="middle"
                  fontSize="11.5" fontWeight="650" className="font-mono-num" fill={phaseColor}
                >
                  {numPart}
                </text>
                <text
                  x={box.x + 47} y={box.y + 26}
                  fontSize="12.5" fontWeight="650" letterSpacing="0.045em" className="@max-[900px]:text-body"
                  fill={pComplete ? surface.phaseTitle : surface.phaseTitleMuted}
                >
                  {namePart}
                </text>
                <text
                  x={box.x + box.w - 16} y={box.y + 25.5} textAnchor="end"
                  className="font-mono-num" fontWeight="550" fontSize="11.5"
                  fill={surface.nodeLabelMuted}
                >
                  {pLit}/{pNodes.length}
                </text>
              </g>
            )
          })}

          {/* Feedback from update to scope */}
          {layout.feedback && (
            <path
              d={layout.feedback}
              fill="none"
              stroke={allLit ? activeChainPrimary : surface.dormantWire}
              strokeWidth="1.25"
              strokeDasharray={allLit ? '8 5' : '3 6'}
              opacity={allLit ? (darkMode ? 0.68 : 0.53) : 0.78}
            />
          )}

          {/* 12 Energy Conduits */}
          {layout.flatNodes.slice(0, -1).map((from, i) => {
            const to = layout.flatNodes[i + 1]
            const fromSt = statuses[from.id] || 'pending'
            const toSt = statuses[to.id] || 'pending'
            const fromLit = fromSt === 'success' || fromSt === 'completed'
            const toLit = toSt === 'success' || toSt === 'completed'
            const toRunning = toSt === 'running'
            const broken =
              fromSt === 'failed' ||
              fromSt === 'interrupted' ||
              toSt === 'failed' ||
              toSt === 'interrupted'

            const midX = (from.x + to.x) / 2
            const pathD = `M ${from.x} ${from.y} C ${midX} ${from.y}, ${midX} ${to.y}, ${to.x} ${to.y}`

            if (broken) {
              const midY = (from.y + to.y) / 2
              return (
                <g key={`${from.id}-${to.id}`}>
                  <path
                    d={pathD}
                    fill="none"
                    stroke={surface.failedColor}
                    strokeWidth="2"
                    strokeDasharray="5 7"
                    opacity="0.75"
                  />
                  <circle
                    cx={midX}
                    cy={midY}
                    r="8"
                    fill={surface.failedNodeFill}
                    stroke={surface.failedColor}
                    strokeWidth="1.5"
                  />
                  <line x1={midX - 3} y1={midY - 3} x2={midX + 3} y2={midY + 3} stroke={surface.failedColor} strokeWidth="1.6" />
                  <line x1={midX + 3} y1={midY - 3} x2={midX - 3} y2={midY + 3} stroke={surface.failedColor} strokeWidth="1.6" />
                </g>
              )
            }

            if (fromLit && toLit) {
              return (
                <path
                  key={`${from.id}-${to.id}`}
                  d={pathD}
                  fill="none"
                  stroke={from.y === to.y ? activeChainPrimary : activeChainGrad}
                  strokeWidth="2.1"
                  strokeLinecap="round"
                />
              )
            }

            if (fromLit && toRunning) {
              return (
                <g key={`${from.id}-${to.id}`}>
                  <path
                    d={pathD}
                    fill="none"
                    stroke={from.y === to.y ? surface.runningColor : 'url(#runningGrad)'}
                    strokeWidth="2.4"
                    strokeDasharray="6 4"
                  />
                  {!reducedMotion && (
                    <circle r="3" fill={surface.runningColor}>
                      <animateMotion dur="1.1s" repeatCount="indefinite" path={pathD} />
                    </circle>
                  )}
                </g>
              )
            }

            return (
              <path
                key={`${from.id}-${to.id}`}
                d={pathD}
                fill="none"
                stroke={surface.dormantWire}
                strokeWidth="1.7"
                strokeDasharray="4 6"
              />
            )
          })}

          {/* 13 Tactile Circular Nodes */}
          {layout.flatNodes.map((n) => {
            const state = statuses[n.id] || 'pending'
            const isLit = state === 'success' || state === 'completed'
            const isRunning = state === 'running'
            const isFailed = state === 'failed' || state === 'interrupted'
            const isSelected = n.id === selectedNode
            const isHovered = n.id === hoveredNode
            const fullName = fullStepLabels[n.id] || n.fallbackName
            const shortName = shortLabels[n.id] || fullName

            const litPrimary = activeChainPrimary
            const litPillBg = activeChainPillBg

            const strokeColor = isFailed
              ? surface.failedColor
              : isRunning
                ? surface.runningColor
                : isLit
                  ? litPrimary
                  : surface.dormantNodeStroke

            const fillColor = isFailed
              ? surface.failedNodeFill
              : isRunning
                ? surface.runningNodeFill
                : isLit
                  ? surface.litNodeFill
                  : surface.dormantNodeFill

            const iconColor = isFailed
              ? surface.failedColor
              : isRunning
                ? surface.runningColor
                : isLit
                  ? litPrimary
                  : surface.dormantIcon

            return (
              <g
                key={n.id}
                transform={`translate(${n.x}, ${n.y})`}
                className="pipeline-step cursor-pointer"
                role="button"
                aria-label={`${fullName} · ${statusLabels[state] || state}`}
                aria-pressed={isSelected}
                tabIndex={0}
                onKeyDown={(event) => {
                  if (event.key !== 'Enter' && event.key !== ' ') return
                  event.preventDefault()
                  onSelectNode(n.id)
                }}
                onClick={() => onSelectNode(n.id)}
                onMouseEnter={() => setHoveredNode(n.id)}
                onMouseLeave={() => setHoveredNode(null)}
              >
                <title>{`${String(n.globalIdx + 1).padStart(2, '0')} · ${fullName} (${statusLabels[state] || state})`}</title>

                <circle className="pipeline-focus" r="30" aria-hidden="true" />
                <g
                  style={{
                    transform: `scale(${isHovered ? 1.05 : isSelected ? 1.03 : 1})`,
                    transformOrigin: '0px 0px',
                    transition: 'transform 160ms cubic-bezier(0.22, 1, 0.36, 1)',
                  }}
                >
                  {/* Refined Same-Tone Halo & Selection Ring */}
                  {(isRunning || isSelected || isHovered) && (
                    <circle
                      r={isSelected ? 26 : 25}
                      fill={
                        isFailed
                          ? darkMode
                            ? 'rgba(240, 104, 104, 0.16)'
                            : 'rgba(201, 59, 43, 0.1)'
                          : isRunning
                            ? darkMode
                              ? 'rgba(245, 185, 81, 0.16)'
                              : 'rgba(201, 122, 16, 0.12)'
                            : isLit
                              ? litPillBg
                              : 'var(--bg-hover)'
                      }
                      stroke={isSelected && !isLit && !isRunning && !isFailed ? surface.selectedRing : strokeColor}
                      strokeWidth={isSelected ? 1.6 : 1}
                      strokeOpacity={isRunning ? 1 : isSelected ? 0.76 : 0.45}
                      strokeDasharray={isRunning ? '4 4' : undefined}
                      opacity={isSelected ? 0.95 : 0.68}
                    >
                      {isRunning && !reducedMotion && (
                        <animateTransform
                          attributeName="transform"
                          type="rotate"
                          from="0"
                          to="360"
                          dur="6s"
                          repeatCount="indefinite"
                        />
                      )}
                    </circle>
                  )}

                  {/* Main Circular Medallion */}
                  <circle
                    r="20.5"
                    fill={fillColor}
                    stroke={strokeColor}
                    strokeWidth={isSelected ? 2.3 : isLit || isRunning || isFailed ? 1.65 : 1.35}
                  />

                  {/* Pure Vector SVG Glyph */}
                  <StepVectorGlyph stepId={n.id} color={iconColor} />

                  {/* Step Index Badge */}
                  <circle
                    cx="15"
                    cy="-15"
                    r="8"
                    fill={isLit ? litPrimary : isFailed ? surface.failedColor : surface.badgeBgDormant}
                    stroke={fillColor}
                    strokeWidth="1.5"
                  />
                  <text
                    x="15"
                    y="-12"
                    textAnchor="middle"
                    fontSize="9"
                    fontWeight="700"
                    className="font-mono-num"
                    fill={isLit || isFailed ? surface.badgeTextLit : surface.badgeTextDormant}
                  >
                    {n.globalIdx + 1}
                  </text>
                </g>

                {/* Minimal 1-word label */}
                <text
                  y={n.y === layout.upperY ? -35 : 42}
                  textAnchor="middle"
                  fontSize="12"
                  className="@max-[900px]:text-body"
                  fontWeight={isSelected || isHovered ? 700 : isLit ? 550 : 500}
                  fill={
                    isSelected
                      ? (isLit ? litPrimary : surface.phaseTitle)
                      : isLit
                        ? surface.nodeLabel
                        : isFailed
                          ? surface.failedColor
                          : surface.nodeLabelMuted
                  }
                >
                  {shortName}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      {/* Harmonized Day/Night Thermal Legend */}
      <div
        className="px-4 sm:px-5 py-2 border-t flex flex-wrap items-center justify-between gap-2 text-caption"
        style={{
          borderColor: 'var(--border-hairline)',
          color: 'var(--ink-muted)',
        }}
      >
        <div className="flex items-center gap-3.5">
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2 h-2 rounded-full"
              style={{ backgroundColor: surface.dormantNodeStroke }}
            />
            {locale === 'en' ? 'Unlit' : '未点亮'}
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="w-2 h-2 rounded-full"
              style={{ backgroundColor: surface.failedColor }}
            />
            {locale === 'en' ? 'Broken' : '中断'}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <span style={{ color: darkMode ? '#86a2ff' : '#3555b8', fontWeight: 500 }}>
            {locale === 'en' ? 'Lower' : '偏弱'}
          </span>
          <div
            className="w-28 h-2 rounded-full"
            style={{ background: surface.legendGrad }}
          />
          <span style={{ color: darkMode ? '#ff886a' : '#bd401d', fontWeight: 600 }}>
            {locale === 'en' ? 'Higher Gain' : '提升更强'}
          </span>
        </div>
      </div>
    </section>
  )
}
