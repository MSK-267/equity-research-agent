import React from 'react'
import { Dices } from 'lucide-react'

function money(v) {
  if (v == null || Number.isNaN(Number(v))) return '-'
  return `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

function pct(v) {
  if (v == null) return '-'
  return `${(v * 100).toFixed(0)}%`
}

// Horizontal range bar: 80% interval (light), 50% interval (strong),
// median tick, and the current market price as a dashed marker.
function RangeBar({ mc, market }) {
  const values = [mc.p10, mc.p90, mc.median, market].filter((v) => v != null)
  let lo = Math.min(...values)
  let hi = Math.max(...values)
  const pad = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1
  lo -= pad
  hi += pad
  const x = (v) => `${(((v - lo) / (hi - lo)) * 100).toFixed(2)}%`
  const w = (a, b) => `${(((b - a) / (hi - lo)) * 100).toFixed(2)}%`

  return (
    <div className="mt-6 mb-10">
      <div className="relative h-10">
        {/* 80% interval */}
        <div
          className="absolute top-3 h-4 rounded bg-teal-400/20"
          style={{ left: x(mc.p10), width: w(mc.p10, mc.p90) }}
          title={`80% interval: ${money(mc.p10)} to ${money(mc.p90)}`}
        />
        {/* 50% interval */}
        <div
          className="absolute top-3 h-4 rounded bg-teal-400/60"
          style={{ left: x(mc.p25), width: w(mc.p25, mc.p75) }}
          title={`50% interval: ${money(mc.p25)} to ${money(mc.p75)}`}
        />
        {/* Median */}
        <div
          className="absolute top-1 h-8 w-0.5 bg-white"
          style={{ left: x(mc.median) }}
          title={`Median: ${money(mc.median)}`}
        />
        {/* Market price */}
        {market != null && (
          <div
            className="absolute top-0 h-10 border-l-2 border-dashed border-amber-400"
            style={{ left: x(market) }}
            title={`Market price: ${money(market)}`}
          />
        )}
      </div>
      <div className="relative h-4 text-[11px] font-mono">
        <span className="absolute -translate-x-1/2 whitespace-nowrap text-slate-400" style={{ left: x(mc.p10) }}>
          {money(mc.p10)}
        </span>
        <span className="absolute -translate-x-1/2 whitespace-nowrap text-white" style={{ left: x(mc.median), top: '1.1rem' }}>
          median {money(mc.median)}
        </span>
        <span className="absolute -translate-x-1/2 whitespace-nowrap text-slate-400" style={{ left: x(mc.p90) }}>
          {money(mc.p90)}
        </span>
        {market != null && (
          <span className="absolute -translate-x-1/2 whitespace-nowrap text-amber-400" style={{ left: x(market), top: '2.2rem' }}>
            market {money(market)}
          </span>
        )}
      </div>
    </div>
  )
}

export default function MonteCarloPanel({ result }) {
  const mc = result?.dcf?.monte_carlo
  if (!mc) return null // older backends, or no calibration file: show nothing
  const market = mc.market_price ?? result?.info?.current_price ?? null

  const stats = [
    ['Median fair value', money(mc.median)],
    ['50% range', `${money(mc.p25)} – ${money(mc.p75)}`],
    ['80% range', `${money(mc.p10)} – ${money(mc.p90)}`],
    ['P(fair value > market)', pct(mc.prob_above_market)],
  ]

  return (
    <div className="rounded-lg bg-navy-900/50 border border-navy-700 p-6">
      <div className="flex items-center gap-2 mb-1">
        <Dices className="w-4 h-4 text-teal-400" />
        <h3 className="text-sm font-semibold text-white">Monte Carlo Valuation</h3>
      </div>
      <p className="text-xs text-slate-500 mb-4">
        {Number(mc.n_sims).toLocaleString()} simulated valuations. Revenue and margin paths resample the
        model's real forecast errors from {mc.calibration_cases} past cases ({mc.calibration_companies} companies);
        WACC and terminal growth also vary. In backtests, 80% ranges held about 79% of realized outcomes.
      </p>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
        {stats.map(([label, value]) => (
          <div key={label} className="rounded bg-navy-800 border border-navy-700 p-3 text-center">
            <div className="text-[11px] text-slate-500 mb-1">{label}</div>
            <div className="text-sm font-bold font-mono text-white">{value}</div>
          </div>
        ))}
      </div>

      <RangeBar mc={mc} market={market} />

      <div className="flex flex-wrap gap-4 text-[11px] text-slate-500">
        <span className="flex items-center gap-1.5"><span className="inline-block w-3 h-2 rounded bg-teal-400/60" /> 50% range</span>
        <span className="flex items-center gap-1.5"><span className="inline-block w-3 h-2 rounded bg-teal-400/20" /> 80% range</span>
        <span className="flex items-center gap-1.5"><span className="inline-block w-0.5 h-3 bg-white" /> median</span>
        {market != null && (
          <span className="flex items-center gap-1.5"><span className="inline-block h-3 border-l-2 border-dashed border-amber-400" /> market price</span>
        )}
      </div>
    </div>
  )
}
