import React from 'react'

const MODEL_SHORT = {
  'gemini-3-flash-preview': 'Gemini 3 Flash',
  'gemini-3.1-flash-lite-preview': 'Gemini 3.1 Lite',
  'gemini-2.5-flash': 'Gemini 2.5 Flash',
  'claude-haiku-4-5-20251001': 'Claude Haiku 4.5',
  'claude-sonnet-4-6': 'Claude Sonnet 4.6',
}

const STEP_ICONS = {
  FETCH_FINANCIALS: '📊',
  FETCH_10K: '📄',
  FETCH_MACRO: '🌐',
  IDENTIFY_PEERS: '🔍',
  FETCH_COMPS: '📈',
  BUILD_PROJECTIONS: '🔧',
  RUN_DCF: '💰',
  COMPUTE_COMPS_VALUATION: '⚖️',
  GENERATE_REPORT: '✍️',
}

export default function StepLog({ steps, isRunning }) {
  if (!steps || steps.length === 0) return null

  return (
    <div className="mt-6 rounded-xl border border-navy-700 bg-navy-800/30 overflow-hidden">
      <div className="px-5 py-3 border-b border-navy-700 flex items-center justify-between">
        <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider">
          Pipeline Steps
        </p>
        {isRunning && (
          <div className="flex items-center gap-1.5">
            <span className="w-1.5 h-1.5 rounded-full bg-teal-400 animate-pulse" />
            <span className="text-xs text-teal-400">Running</span>
          </div>
        )}
      </div>

      <div className="divide-y divide-navy-700/50">
        {steps.map((step, i) => {
          const isLast = i === steps.length - 1
          const modelLabel = step.model ? MODEL_SHORT[step.model] || step.model : null

          return (
            <div
              key={i}
              className={`flex items-start gap-3 px-5 py-2.5 ${
                isLast && isRunning ? 'bg-teal-400/5' : ''
              }`}
            >
              {/* Step number */}
              <span className="text-xs font-mono text-slate-600 mt-0.5 w-4 shrink-0">
                {step.step}
              </span>

              {/* Icon */}
              <span className="text-sm mt-0.5 shrink-0">
                {STEP_ICONS[step.action] || '▸'}
              </span>

              {/* Action + model */}
              <div className="flex-1 min-w-0">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-sm font-mono text-slate-300">
                    {step.action}
                  </span>
                  {modelLabel && (
                    <span className="text-xs px-1.5 py-0.5 rounded bg-purple-400/10 border border-purple-400/20 text-purple-300 font-mono">
                      {modelLabel}
                    </span>
                  )}
                  {isLast && isRunning && (
                    <span className="text-xs text-teal-400 animate-pulse">
                      running…
                    </span>
                  )}
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}