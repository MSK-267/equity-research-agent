import React from 'react'
import { TrendingUp, TrendingDown, DollarSign, BarChart3, Dices } from 'lucide-react'

function fmt(val) {
  if (val == null || val === 'N/A') return '-'
  return `$${Number(val).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

export default function MetricCards({ result, ticker }) {
  const info = result?.info || {}
  const dcf = result?.dcf || {}

  const cards = [
    {
      label: 'Current Price',
      value: fmt(info.current_price),
      icon: DollarSign,
      color: 'text-slate-300',
    },
    {
      label: 'DCF Base Case',
      value: fmt(dcf.base_price),
      icon: BarChart3,
      color: 'text-teal-400',
    },
    {
      label: 'Bull Case',
      value: fmt(dcf.bull_price),
      icon: TrendingUp,
      color: 'text-emerald-400',
    },
    {
      label: 'Bear Case',
      value: fmt(dcf.bear_price),
      icon: TrendingDown,
      color: 'text-red-400',
    },
  ]

  const mc = dcf.monte_carlo
  if (mc) {
    cards.splice(2, 0, {
      label: 'Monte Carlo Median',
      value: fmt(mc.median),
      sub: mc.prob_above_market != null
        ? `${Math.round(mc.prob_above_market * 100)}% chance above market`
        : `80%: ${fmt(mc.p10)} – ${fmt(mc.p90)}`,
      icon: Dices,
      color: 'text-sky-400',
    })
  }

  return (
    <div className={`mt-8 grid grid-cols-2 ${cards.length > 4 ? 'md:grid-cols-5' : 'md:grid-cols-4'} gap-4`}>
      {cards.map((c) => (
        <div
          key={c.label}
          className="p-5 rounded-lg bg-navy-800 border border-navy-700 hover:border-teal-400/20 transition-colors"
        >
          <div className="flex items-center gap-2 mb-2">
            <c.icon className={`w-4 h-4 ${c.color}`} />
            <span className="text-xs text-slate-500 uppercase tracking-wider">
              {c.label}
            </span>
          </div>
          <div className={`text-2xl font-bold font-mono ${c.color}`}>
            {c.value}
          </div>
          {c.sub && <div className="mt-1 text-[11px] text-slate-500">{c.sub}</div>}
        </div>
      ))}
    </div>
  )
}