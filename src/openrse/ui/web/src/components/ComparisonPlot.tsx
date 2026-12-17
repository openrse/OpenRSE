import type { RunSummary, TrendPoint } from '../types'
import { formatMetric } from '../lib/constants'
import { UI_TEXT, metricLabel, type Locale } from '../lib/i18n'
import { usePlotWidth } from '../lib/usePlotWidth'

function measuredPoints(trends: TrendPoint[], metric: string) {
  return trends.flatMap(p => {
    const value = p.metrics?.[metric]
    if (p.status !== 'success' || (p.kind !== 'baseline' && p.kind !== 'formal') ||
        typeof value !== 'number' || !Number.isFinite(value)) return []
    return [{ id: p.id, round: p.round, value }]
  }).sort((a, b) => a.round - b.round)
}

type Series = ReturnType<typeof measuredPoints>

function Plot({ series, run, locale }: { series: Series[]; run: RunSummary; locale: Locale }) {
  const t = UI_TEXT[locale]
  const [ref, width] = usePlotWidth()
  const all = series.flat()
  const values = all.map(p => p.value)
  const min = Math.min(...values)
  const max = Math.max(...values)
  const margin = (max - min) * 0.15 || Math.abs(max) * 0.05 || 0.05
  const low = min - margin
  const span = max + margin - low
  const ticks = [0, 0.5, 1].map(part => formatMetric(low + part * span, span < 0.001 ? 6 : 4))
  const left = 18 + Math.max(...ticks.map(s => s.length)) * 8
  const w = Math.max(240, width)
  const plotWidth = w - left - 22
  const rounds = [...new Set(all.map(p => p.round))].sort((a, b) => a - b)
  const first = rounds[0], last = rounds[rounds.length - 1]
  const x = (round: number) => left + plotWidth * (first === last ? 0.5 : (round - first) / (last - first))
  const y = (score: number) => 136 - 120 * (score - low) / span
  const label = (r: number) => r === 0 ? t.baseTab : `R${r}`
  const visibleRounds: number[] = []
  for (const round of rounds) {
    if (round === first || round === last ||
        (x(round) - x(visibleRounds[visibleRounds.length - 1]) >= 48 && x(last) - x(round) >= 48)) {
      visibleRounds.push(round)
    }
  }

  return (
    <figure ref={ref} className="min-w-0">
      <figcaption className="flex flex-wrap items-baseline justify-between gap-1 mb-2">
        <span className="text-control font-semibold">{t.roundScores}</span>
        <span className="dialog-hint">
          {series.some(points => new Set(points.map(p => p.round)).size < points.length)
            ? t.multiScoreHint : t.scoreHint}
        </span>
      </figcaption>
      <svg className="compare-chart block w-full font-mono-num text-caption" role="img"
        aria-label={`${t.roundScores} · ${metricLabel(run.metric)}`} viewBox={`0 0 ${w} 164`}>
        {ticks.map((tick, i) => (
          <g key={i}>
            <line x1={left - 6} x2={w - 10} y1={136 - i * 60} y2={136 - i * 60}
              stroke="var(--border-strong)" strokeDasharray="3 4" />
            <text x={left - 14} y={140 - i * 60} textAnchor="end" fill="var(--ink-muted)">{tick}</text>
          </g>
        ))}
        {visibleRounds.map(r => (
          <text key={r} x={x(r)} y={160} textAnchor="middle" fill="var(--ink-muted)">{label(r)}</text>
        ))}
        {series.map((points, index) => {
          // Multiple formal candidates may share a round. Connect the best and retain every measurement.
          const best = new Map<number, Series[number]>()
          for (const p of points) {
            const prior = best.get(p.round)
            if (!prior || (run.direction === 'min' ? p.value < prior.value : p.value > prior.value)) {
              best.set(p.round, p)
            }
          }
          const color = index === 0 ? 'var(--chart-series-a)' : 'var(--chart-series-b)'
          return (
            <g key={index}>
              {best.size > 1 && (
                <polyline points={[...best.values()].map(p => `${x(p.round)},${y(p.value)}`).join(' ')}
                  fill="none" stroke={color} strokeWidth="2" strokeDasharray={index ? '5 4' : undefined}
                  strokeLinejoin="round" />
              )}
              {points.map(p => (
                <circle key={p.id} cx={x(p.round)} cy={y(p.value)}
                  r={p === best.get(p.round) ? (index ? 5 : 3.5) : 2.5}
                  fill={index ? 'none' : color} stroke={index ? color : 'var(--bg-surface)'}
                  strokeWidth={index ? 2 : 1} pointerEvents="all">
                  <title>{index ? t.studyB : t.studyA} · {p.id} · {formatMetric(p.value)}</title>
                </circle>
              ))}
            </g>
          )
        })}
      </svg>
    </figure>
  )
}

export function ComparisonPlot({ trends, run, locale }: { trends: TrendPoint[][]; run: RunSummary; locale: Locale }) {
  const t = UI_TEXT[locale]
  const series = trends.map(points => measuredPoints(points, run.metric))
  if (series.some(points => !points.length)) return <p className="dialog-hint">{t.incompleteTrends}</p>
  return <Plot series={series} run={run} locale={locale} />
}
