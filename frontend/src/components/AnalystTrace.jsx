import React, { useState } from 'react'

const CONFIDENCE_COLORS = {
  high: 'text-green-400 bg-green-400/10 border-green-400/20',
  medium: 'text-teal-400 bg-teal-400/10 border-teal-400/20',
  low: 'text-slate-400 bg-slate-400/10 border-slate-400/20',
}

const TONE_COLORS = {
  bullish: 'text-green-400',
  Bullish: 'text-green-400',
  neutral: 'text-slate-300',
  Neutral: 'text-slate-300',
  cautious: 'text-amber-400',
  Cautious: 'text-amber-400',
  bearish: 'text-red-400',
  Bearish: 'text-red-400',
}

function ConfidenceBadge({ confidence }) {
  const cls = CONFIDENCE_COLORS[confidence] || CONFIDENCE_COLORS.low
  return (
    <span className={`text-xs px-2 py-0.5 rounded border font-mono ${cls}`}>
      {confidence}
    </span>
  )
}

export default function AnalystTrace({ result }) {
  const trace = result?.analyst_trace
  const [expanded, setExpanded] = useState(true)

  if (!trace || (!trace.forward_signals && !trace.proposals)) return null

  const signals = trace.forward_signals || {}
  const proposals = trace.proposals || {}
  const appliedCount = trace.applied_override_count || 0
  const totalCount = Object.keys(proposals).length
  const tone = signals.management_tone || 'not assessed'
  const toneColor = TONE_COLORS[tone] || 'text-slate-300'

  const proposalEntries = Object.entries(proposals).filter(([, v]) => typeof v === 'object' && v !== null)

  return (
    <div className="mt-6 rounded-xl border border-navy-700 bg-navy-800/50 overflow-hidden">
      {/* Header */}
      <button
        className="w-full flex items-center justify-between px-5 py-4 hover:bg-navy-700/30 transition-colors"
        onClick={() => setExpanded(e => !e)}
      >
        <div className="flex items-center gap-3">
          <div className="w-7 h-7 rounded-lg bg-teal-400/10 flex items-center justify-center">
            <span className="text-teal-400 text-xs">🧠</span>
          </div>
          <div className="text-left">
            <p className="text-sm font-semibold text-white">AI Analyst Layer</p>
            <p className="text-xs text-slate-500">
              10-K MD&A → forward signals → assumption overrides
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <span className={`text-sm font-medium ${toneColor}`}>
            {tone.charAt(0).toUpperCase() + tone.slice(1)} tone
          </span>
          <span className="text-xs text-slate-400">
            {appliedCount}/{totalCount} overrides applied
          </span>
          <span className="text-slate-500 text-xs">{expanded ? '▲' : '▼'}</span>
        </div>
      </button>

      {expanded && (
        <div className="border-t border-navy-700 px-5 py-4 space-y-5">

          {/* Forward Signals */}
          {Object.keys(signals).length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">
                Forward Signals (from MD&A)
              </p>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {signals.revenue_guidance && signals.revenue_guidance !== 'not discussed' && (
                  <div className="rounded-lg bg-navy-700/50 px-4 py-3">
                    <p className="text-xs text-slate-500 mb-1">Revenue Guidance</p>
                    <p className="text-sm text-slate-200">{signals.revenue_guidance}</p>
                  </div>
                )}
                {signals.margin_commentary && signals.margin_commentary !== 'not discussed' && (
                  <div className="rounded-lg bg-navy-700/50 px-4 py-3">
                    <p className="text-xs text-slate-500 mb-1">Margin Commentary</p>
                    <p className="text-sm text-slate-200">{signals.margin_commentary}</p>
                  </div>
                )}
                {signals.capex_plans && signals.capex_plans !== 'not discussed' && signals.capex_plans !== 'in line with history' && (
                  <div className="rounded-lg bg-navy-700/50 px-4 py-3">
                    <p className="text-xs text-slate-500 mb-1">CapEx Plans</p>
                    <p className="text-sm text-slate-200">{signals.capex_plans}</p>
                  </div>
                )}
                {signals.key_risks && signals.key_risks.length > 0 && (
                  <div className="rounded-lg bg-navy-700/50 px-4 py-3">
                    <p className="text-xs text-slate-500 mb-1">Key Risks</p>
                    <ul className="space-y-1">
                      {(Array.isArray(signals.key_risks) ? signals.key_risks : [signals.key_risks]).slice(0, 3).map((r, i) => (
                        <li key={i} className="text-sm text-slate-300 flex gap-2">
                          <span className="text-amber-400 mt-0.5">▸</span>
                          <span>{r}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Proposals */}
          {proposalEntries.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-3">
                Assumption Proposals
              </p>
              <div className="space-y-2">
                {proposalEntries.map(([key, proposal]) => {
                  const conf = proposal.confidence || 'low'
                  const applied = conf === 'medium' || conf === 'high'
                  const val = proposal.value
                  const valStr = val != null ? `${(val * 100).toFixed(1)}%` : '-'

                  return (
                    <div
                      key={key}
                      className={`rounded-lg px-4 py-3 border ${applied
                        ? 'bg-teal-400/5 border-teal-400/20'
                        : 'bg-navy-700/30 border-navy-600/30'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1">
                        <div className="flex items-center gap-2">
                          <span className={`text-xs ${applied ? 'text-teal-400' : 'text-slate-500'}`}>
                            {applied ? '✓' : '✗'}
                          </span>
                          <span className="text-sm font-mono text-slate-300">
                            {key.replace(/_/g, ' ')}
                          </span>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className={`text-sm font-semibold ${applied ? 'text-teal-300' : 'text-slate-500'}`}>
                            {valStr}
                          </span>
                          <ConfidenceBadge confidence={conf} />
                        </div>
                      </div>
                      {proposal.reasoning && (
                        <p className="text-xs text-slate-500 pl-5">{proposal.reasoning}</p>
                      )}
                    </div>
                  )
                })}
              </div>
              {appliedCount === 0 && (
                <p className="text-xs text-slate-500 mt-2 italic">
                  No overrides applied - MD&A lacked sufficient forward guidance to justify changing ratio-derived defaults.
                </p>
              )}
            </div>
          )}

        </div>
      )}
    </div>
  )
}