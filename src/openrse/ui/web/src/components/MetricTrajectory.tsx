import { useMemo, useState } from 'react'
import { usePlotWidth } from '../lib/usePlotWidth'
import { Award, TrendingUp, TrendingDown } from 'lucide-react'
import type { TrendPoint } from '../types'
import { formatDelta, formatMetric } from '../lib/constants'
import { UI_TEXT, metricLabel, type Locale } from '../lib/i18n'
import { StatusPill } from './StatusPill'

interface MetricTrajectoryProps {
  trends: TrendPoint[]
  metric: string
  direction: string
  baseline?: number | null
  champion?: number | null
  currentRound: number
  onSelectRound: (round: number) => void
  locale: Locale
}

export function MetricTrajectory({
  trends,
  metric,
  direction,
  baseline,
  champion,
  currentRound,
  onSelectRound,
  locale,
}: MetricTrajectoryProps) {
  const [hoverId, setHoverId] = useState<string | null>(null)
  const [showTable, setShowTable] = useState(false)
  const [showProbes, setShowProbes] = useState(false)
  const t = UI_TEXT[locale]

  // Short trials can be orders of magnitude below the formal scores. Exclude them
  // from both axes until requested, while keeping all attempts in the table.
  const { allScores, comparable } = useMemo(() => {
    const allScores = trends.filter((pt) =>
      (pt.kind === 'baseline' || pt.kind === 'formal' || pt.kind === 'probe') &&
      pt.status === 'success' && Number.isFinite(pt.metrics?.[metric]),
    )
    return { allScores, comparable: allScores.filter((pt) => pt.kind !== 'probe') }
  }, [trends, metric])
  const probeCount = allScores.length - comparable.length
  const points = showProbes ? allScores : comparable

  // Compare unrounded, successful scores with the recorded champion. Probes are not eligible.
  const winners = useMemo(() => new Set(comparable.filter(point =>
    point.metrics[metric] === champion
  )), [comparable, metric, champion])
  const baselineBest = comparable.some(point => point.kind === 'baseline' && winners.has(point))
  const bestLabel = winners.size > 1 ? t.tiedBest : t.bestBadge

  const [plotRef, width] = usePlotWidth()
  const chart = useMemo(() => {
    const W = Math.max(width, 240)
    const H = Math.round(Math.min(184, Math.max(154, W * 0.16)))
    const padR = 16
    const padT = 18
    const padB = 36
    const vals = points.map((p) => p.metrics[metric] as number)
    const hasBaseline = typeof baseline === 'number' && Number.isFinite(baseline)
    if (hasBaseline) vals.push(baseline)
    const minVal = vals.length ? Math.min(...vals) : 0
    const maxVal = vals.length ? Math.max(...vals) : 0
    const rawSpan = maxVal - minVal
    const padSpan = rawSpan > 0 ? rawSpan * 0.2 : Math.abs(maxVal) * 0.05 || 0.05
    const low = minVal - padSpan
    const span = maxVal + padSpan - low || 1
    const tickDigits = rawSpan > 0 && rawSpan < 0.001 ? 6 : 4
    const plotH = H - padT - padB
    const yFor = (v: number) => padT + plotH - ((v - low) / span) * plotH
    const ticks = [0, 0.5, 1].map((ratio) => ({
      y: padT + (1 - ratio) * plotH,
      label: (low + ratio * span).toFixed(tickDigits),
    }))
    const padL = 16 + Math.max(...ticks.map((tick) => tick.label.length)) * 8
    const plotW = W - padL - padR
    const inset = Math.min(26, plotW * 0.12)
    const baselineY = hasBaseline ? yFor(baseline) : null
    const coords = points.map((point, i) => {
      const value = vals[i]
      const fraction = points.length === 1 ? 0.5 : i / (points.length - 1)
      const x = padL + inset + fraction * (plotW - 2 * inset)
      const y = yFor(value)
      const label = point.id.length > 16 ? `${point.id.slice(0, 9)}…${point.id.slice(-6)}` : point.id
      const score = formatMetric(value)
      // Reserve space for both labels. Keep the endpoints inside the plot, away from the scale.
      const half = Math.max(label.length, score.length) * 4
      const labelX = Math.max(padL - 6 + half, Math.min(W - 2 - half, x))
      const best = winners.has(point)
      const priority = point.round === currentRound ? 3 : best ? 2 : i === 0 || i === points.length - 1 ? 1 : 0
      return { x, y, value, point, score, label, half, labelX, priority, best, showLabel: false }
    })

    // Keep all points interactive. Only thin the labels when their footprints overlap.
    const occupied: { left: number; right: number }[] = []
    for (const c of [...coords].sort((a, b) => b.priority - a.priority)) {
      const left = c.labelX - c.half - 6
      const right = c.labelX + c.half + 6
      if (occupied.some((slot) => slot.left < right && left < slot.right)) continue
      c.showLabel = true
      occupied.push({ left, right })
    }
    const line = coords.filter(({ point }) => point.kind === 'baseline' || point.kind === 'formal')
    return { W, H, padL, padR, padT, padB, coords, line, ticks, baselineY }
  }, [width, points, metric, baseline, winners, currentRound])

  const hovered = chart.coords.find(({ point }) => point.id === hoverId)

  return (
    <section className="surface-card rounded-2xl overflow-hidden">
      <div
        className="px-4 sm:px-5 py-2.5 border-b flex flex-wrap items-center justify-between gap-x-4 gap-y-2"
        style={{ borderColor: 'var(--border-hairline)' }}
      >
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 min-w-0">
          <h2 className="flex items-center gap-2.5 font-display text-section font-semibold tracking-tight">
            {direction === 'min' ? (
              <TrendingDown className="w-4 h-4 shrink-0 text-[var(--accent)]" />
            ) : (
              <TrendingUp className="w-4 h-4 shrink-0 text-[var(--accent)]" />
            )}
            {t.trajectoryTitle}
          </h2>
          <span className="inline-flex flex-wrap items-baseline gap-x-2 text-caption text-[var(--ink-muted)]">
            <span title={metric} className="font-mono-num text-control text-[var(--ink-secondary)] [overflow-wrap:anywhere]">{metricLabel(metric)}</span>
            {direction === 'min' ? t.lowerBetter : t.higherBetter}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-caption text-[var(--ink-muted)]">
          {chart.baselineY !== null && (
            <span className="inline-flex items-center gap-1.5">
              <span className="w-5 border-t border-dashed" />
              {t.baseline} <span className="font-mono-num">{formatMetric(baseline)}</span>
              {baselineBest && <span className="font-medium text-[var(--ink-secondary)]">· {bestLabel}</span>}
            </span>
          )}
          {probeCount > 0 && (
            <button
              type="button"
              aria-pressed={showProbes}
              onClick={() => setShowProbes((v) => !v)}
              className="btn-quiet inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md font-medium"
              style={{ borderColor: showProbes ? 'var(--accent)' : 'var(--border-control)' }}
            >
              <span aria-hidden="true" className="h-2 w-2 rounded-full border border-[var(--accent)]" />
              {t.showProbes} ({probeCount})
            </button>
          )}
          {trends.length > 0 && (
            <button
              type="button"
              aria-expanded={showTable}
              onClick={() => setShowTable((v) => !v)}
              className="btn-pill px-2 py-0.5 rounded-md font-medium"
            >
              {showTable
                ? locale === 'en' ? 'Hide Table' : '收起明细'
                : locale === 'en' ? `Table (${trends.length})` : `明细 (${trends.length})`}
            </button>
          )}
        </div>
      </div>

      {/* SVG Plot */}
      <div ref={plotRef} className="mx-4 my-2.5 relative">
        {points.length === 0 ? (
          <div
            className="h-[116px] rounded-xl border border-dashed flex flex-col items-center justify-center gap-1 paper-grid"
            style={{ borderColor: 'var(--border-hairline)', color: 'var(--ink-muted)' }}
          >
            <span className="text-control font-medium">{probeCount > 0 ? t.waitingFormal : t.waitingEval}</span>
          </div>
        ) : (
          <div className="relative">
            <svg
              viewBox={`0 0 ${chart.W} ${chart.H}`}
              className="w-full block select-none"
              height={chart.H}
              role="group"
              aria-label={t.trajectoryTitle}
              onMouseLeave={() => setHoverId(null)}
            >
              <defs>
                <linearGradient id="spruceArea" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--hot)" stopOpacity="0.14" />
                  <stop offset="100%" stopColor="var(--hot)" stopOpacity="0.0" />
                </linearGradient>
              </defs>

              {chart.ticks.map((tick, i) => (
                <g key={i}>
                  <line
                    x1={chart.padL}
                    x2={chart.W - chart.padR}
                    y1={tick.y}
                    y2={tick.y}
                    stroke="var(--border-hairline)"
                    strokeWidth="1"
                    strokeDasharray="3 4"
                  />
                  <text
                    x={chart.padL - 14}
                    y={tick.y + 3.5}
                    textAnchor="end"
                    className="font-mono-num"
                    fontSize="12"
                    fill="var(--ink-muted)"
                  >
                    {tick.label}
                  </text>
                </g>
              ))}

              {chart.baselineY !== null && (
                <g>
                  <line
                    x1={chart.padL}
                    x2={chart.W - chart.padR}
                    y1={chart.baselineY}
                    y2={chart.baselineY}
                    stroke="var(--ink-muted)"
                    strokeWidth="1"
                    strokeDasharray="4 4"
                    opacity="0.72"
                  />
                </g>
              )}

              {chart.line.length > 1 && (
                <>
                  <path
                    d={`M ${chart.line[0].x} ${chart.H - chart.padB} L ${chart.line
                      .map((c) => `${c.x} ${c.y}`)
                      .join(' L ')} L ${chart.line[chart.line.length - 1].x} ${chart.H - chart.padB} Z`}
                    fill="url(#spruceArea)"
                  />
                  <polyline
                    points={chart.line.map((c) => `${c.x},${c.y}`).join(' ')}
                    fill="none"
                    stroke="var(--hot)"
                    strokeWidth="2.25"
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                </>
              )}

              {hovered && (
                <line
                  x1={hovered.x}
                  x2={hovered.x}
                  y1={chart.padT}
                  y2={chart.H - chart.padB}
                  stroke="var(--hot)"
                  strokeWidth="1"
                  strokeDasharray="3 3"
                  opacity="0.5"
                />
              )}

              {chart.coords.map((c, idx) => {
                const isBaselinePt = c.point.kind === 'baseline'
                const isChampion = c.best
                const isActiveRound = c.point.round === currentRound
                const isHovered = c === hovered
                const dotColor = isBaselinePt ? 'var(--ink-secondary)' : 'var(--hot)'
                const ringColor = isBaselinePt ? 'var(--ink-muted)' : 'var(--hot)'
                const nearBaseline = chart.baselineY !== null &&
                  c.y - chart.baselineY > 6 && c.y - chart.baselineY < 30
                const steepDrop = [chart.coords[idx - 1], chart.coords[idx + 1]].some(
                  (adjacent) => adjacent && c.y - adjacent.y > 0.35 * Math.abs(c.x - adjacent.x),
                )
                const labelBelow = (nearBaseline || steepDrop) && c.y + 24 < chart.H - 23
                const scoreY = labelBelow ? c.y + 24 : c.y - 15

                return (
                  <g
                    key={c.point.id}
                    className="metric-point cursor-pointer"
                    tabIndex={0}
                    role="button"
                    aria-label={`${c.point.id} · ${c.point.kind} · ${metric} ${formatMetric(c.value)}${isChampion ? ` · ${bestLabel}` : ''}`}
                    onFocus={() => setHoverId(c.point.id)}
                    onBlur={() => setHoverId(null)}
                    onKeyDown={(event) => {
                      if (event.key !== 'Enter' && event.key !== ' ') return
                      event.preventDefault()
                      onSelectRound(c.point.round)
                    }}
                    onClick={() => onSelectRound(c.point.round)}
                    onMouseEnter={() => setHoverId(c.point.id)}
                    onMouseLeave={() => setHoverId(null)}
                  >
                    <circle cx={c.x} cy={c.y} r="15" fill="transparent" />
                    <circle className="metric-focus" aria-hidden="true" cx={c.x} cy={c.y} r="12.5" />
                    {/* Active round ring or benchmark.css style outer ring */}
                    {(isActiveRound || isChampion || isHovered) && (
                      <circle
                        cx={c.x}
                        cy={c.y}
                        r={isActiveRound ? 10 : isHovered ? 9 : 7.5}
                        fill={dotColor}
                        fillOpacity={isActiveRound ? 0.14 : 0.16}
                        stroke={isActiveRound ? dotColor : 'none'}
                        strokeWidth={isActiveRound ? 1.5 : 0}
                        strokeDasharray={isActiveRound ? '2.5 2.5' : undefined}
                      />
                    )}
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={isActiveRound || isHovered ? 6 : 5.2}
                      fill={c.point.kind === 'probe' ? 'var(--bg-surface-solid)' : dotColor}
                      stroke="var(--bg-surface-solid)"
                      strokeWidth="2"
                    />
                    <circle
                      cx={c.x}
                      cy={c.y}
                      r={isActiveRound || isHovered ? 6.8 : 6}
                      fill="none"
                      stroke={ringColor}
                      strokeWidth="1"
                    />
                    {c.showLabel && (
                      <text
                        x={c.labelX}
                        y={chart.H - 7}
                        textAnchor="middle"
                        fontSize="12"
                        className="font-mono-num"
                        fill={isActiveRound || isHovered ? 'var(--rust)' : 'var(--ink-secondary)'}
                        fontWeight={isActiveRound || isHovered ? 700 : 480}
                      >
                        {c.label}
                      </text>
                    )}
                    {c.showLabel && (
                      <text
                        x={c.labelX}
                        y={scoreY < chart.padT + 12 ? chart.padT - 5 : scoreY}
                        paintOrder="stroke"
                        stroke="var(--bg-surface-solid)"
                        strokeWidth="3"
                        textAnchor="middle"
                        fontSize="12"
                        className="font-mono-num"
                        fill={
                          isBaselinePt
                            ? 'var(--ink-secondary)'
                            : isHovered || isChampion
                              ? 'var(--rust)'
                              : 'var(--ink-primary)'
                        }
                        fontWeight={isHovered || isChampion ? 700 : 600}
                      >
                        {c.score}
                      </text>
                    )}
                  </g>
                )
              })}
            </svg>

            {hovered && (
              <div
                className="modal-surface absolute max-w-full w-max [overflow-wrap:anywhere] pointer-events-none px-3 py-2 rounded-lg text-caption z-10"
                style={{
                  [hovered.x < chart.W / 2 ? 'left' : 'right']: 0,
                  [hovered.y < chart.H / 2 ? 'bottom' : 'top']: 0,
                }}
              >
                <div className="flex items-center gap-2 font-semibold mb-0.5">
                  <span className="font-mono-num">{hovered.point.id}</span>
                  <span
                    className="text-caption uppercase px-1.5 py-0.5 rounded"
                    style={{
                      backgroundColor: 'var(--bg-canvas)',
                      color: 'var(--ink-muted)',
                    }}
                  >
                    {hovered.point.kind}
                  </span>
                </div>
                <div className="font-mono-num text-control font-semibold" style={{ color: 'var(--accent)' }}>
                  {metric}: {hovered.value.toFixed(6)}
                </div>
                {(() => {
                  const d = formatDelta(hovered.value, baseline, direction)
                  if (hovered.point.kind !== 'formal' || !d || d.neutral) return null
                  return (
                    <div
                      className="font-mono-num text-caption"
                      style={{
                        color: d.positive ? 'var(--status-success-fg)' : 'var(--status-error-fg)',
                      }}
                    >
                      {t.colDelta} {d.text}
                    </div>
                  )
                })()}
              </div>
            )}
          </div>
        )}
      </div>

      {/* Candidate results table (collapsible to keep focus on hero canvas) */}
      {showTable && trends.length > 0 && (
        <div className="border-t overflow-x-auto" style={{ borderColor: 'var(--border-hairline)' }}>
          <table className="w-full text-left border-collapse text-control whitespace-nowrap">
            <thead>
              <tr
                className="border-b text-caption uppercase tracking-wider"
                style={{
                  backgroundColor: 'var(--bg-subtle)',
                  borderColor: 'var(--border-hairline)',
                  color: 'var(--ink-muted)',
                }}
              >
                <th className="py-2.5 px-4 sm:pl-5 font-semibold">{t.colExperiment}</th>
                <th className="py-2.5 px-3 font-semibold">{t.colKind}</th>
                <th className="py-2.5 px-3 font-semibold">{t.colStatus}</th>
                <th className="py-2.5 px-3 font-semibold text-right font-mono-num">{metric}</th>
                <th className="py-2.5 px-4 sm:pr-5 font-semibold text-right">{t.colDelta}</th>
              </tr>
            </thead>
            <tbody>
              {trends.map((item) => {
                const val = item.metrics?.[metric]
                const isChamp = winners.has(item)
                const delta = item.kind === 'formal' && item.status === 'success'
                  ? formatDelta(val, baseline, direction)
                  : null

                return (
                  <tr
                    key={item.id}
                    className="border-b last:border-b-0 hover:bg-[var(--bg-subtle)]"
                    style={{ borderColor: 'var(--border-hairline)' }}
                  >
                    <td className="py-2.5 px-4 sm:pl-5 font-mono-num font-medium">
                      <div className="flex items-center gap-2">
                        <span>{item.id}</span>
                        {isChamp && (
                          <span
                            className="inline-flex items-center gap-0.5 text-caption px-1.5 py-0.5 rounded-full font-sans font-semibold"
                            style={{
                              backgroundColor: 'var(--accent-soft)',
                              color: 'var(--accent)',
                            }}
                          >
                            <Award className="w-3 h-3" />
                            {bestLabel}
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className="text-caption font-mono-num px-1.5 py-0.5 rounded border"
                        style={{
                          backgroundColor: 'var(--bg-canvas)',
                          borderColor: 'var(--border-hairline)',
                          color: 'var(--ink-secondary)',
                        }}
                      >
                        {item.kind}
                      </span>
                    </td>
                    <td className="py-2.5 px-3">
                      <StatusPill status={item.status} locale={locale} compact />
                    </td>
                    <td
                      className="py-2.5 px-3 text-right font-mono-num font-semibold"
                      style={{ color: isChamp ? 'var(--accent)' : 'var(--ink-primary)' }}
                    >
                      {formatMetric(val)}
                    </td>
                    <td className="py-2.5 px-4 sm:pr-5 text-right font-mono-num">
                      {delta ? (
                        <span
                          className="text-caption font-medium px-1.5 py-0.5 rounded"
                          style={{
                            color: delta.neutral
                              ? 'var(--ink-muted)'
                              : delta.positive
                                ? 'var(--status-success-fg)'
                                : 'var(--status-error-fg)',
                            backgroundColor: delta.neutral
                              ? 'transparent'
                              : delta.positive
                                ? 'var(--status-success-bg)'
                                : 'var(--status-error-bg)',
                          }}
                        >
                          {delta.text}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--ink-muted)' }}>—</span>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
