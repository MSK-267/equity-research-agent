import React, { useState, useCallback, useRef } from 'react'
import TickerInput from './components/TickerInput'
import StepLog from './components/StepLog'
import MetricCards from './components/MetricCards'
import ResultTabs from './components/ResultTabs'
import AnalystTrace from './components/AnalystTrace'

const API_BASE =
  import.meta.env.MODE === 'development'
    ? '/api'
    : `${import.meta.env.VITE_API_URL}/api`

export default function App() {
  const [ticker, setTicker] = useState('')
  const [status, setStatus] = useState('idle') // idle | running | done | error
  const [steps, setSteps] = useState([])
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const runAnalysis = useCallback(async (tickerInput) => {
    const t = tickerInput.toUpperCase().trim()
    if (!t) return

    setTicker(t)
    setStatus('running')
    setSteps([])
    setResult(null)
    setError(null)

    try {
      const eventSource = new EventSource(`${API_BASE}/analyze/stream/${t}`)
      const completed = { current: false }

      eventSource.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data)

          if (data.type === 'step') {
            // A step arrives when it starts and again (with its model) when an
            // LLM step finishes: update the existing entry instead of adding one.
            setSteps((prev) => {
              const i = prev.findIndex((s) => s.step === data.step)
              if (i === -1) return [...prev, data]
              const next = prev.slice()
              next[i] = data
              return next
            })
          } else if (data.type === 'error') {
            setError(data.message || 'Pipeline failed. Check backend logs.')
            setStatus('error')
          } else if (data.type === 'result') {
            setResult(data.result)
            completed.current = true
            setStatus('done')
          } else if (data.type === 'done') {
            completed.current = true
            eventSource.close()
          }
        } catch (parseErr) {
          console.warn('Failed to parse SSE event:', parseErr)
        }
      }

      eventSource.onerror = () => {
        eventSource.close()
        if (!completed.current) {
          // Only show error if we never received a result
          setStatus('error')
          setError('Connection lost. Try the non-streaming endpoint.')
        }
      }
    } catch (err) {
      // Fallback to POST endpoint
      try {
        const res = await fetch(`${API_BASE}/analyze`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ticker: t }),
        })
        const data = await res.json()
        setSteps(data.steps || [])
        setResult(data.result)
        setStatus('done')
      } catch (e) {
        setError(e.message)
        setStatus('error')
      }
    }
  }, [])

  return (
    <div className="min-h-screen bg-navy-900">
      {/* Header */}
      <header className="border-b border-navy-700 px-6 py-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-teal-400/10 flex items-center justify-center">
              <span className="text-teal-400 text-lg font-bold">E</span>
            </div>
            <div>
              <h1 className="text-lg font-bold text-white tracking-tight">
                Equity Research Agent
              </h1>
              <p className="text-xs text-slate-500">
                Autonomous financial analysis powered by AI
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <span className="px-2 py-1 rounded bg-navy-800 border border-navy-700">
              Gemini
            </span>
            <span className="px-2 py-1 rounded bg-navy-800 border border-navy-700">
              SEC EDGAR
            </span>
            <span className="px-2 py-1 rounded bg-navy-800 border border-navy-700">
              FRED
            </span>
          </div>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-6 py-8">
        {/* Ticker Input */}
        <TickerInput onSubmit={runAnalysis} isLoading={status === 'running'} />

        {/* Step Log (shown while running or after completion) */}
        {steps.length > 0 && (
          <StepLog steps={steps} isRunning={status === 'running'} />
        )}

        {/* Error */}
        {status === 'error' && (
          <div className="mt-6 p-4 rounded-lg bg-red-500/10 border border-red-500/30 text-red-400 text-sm">
            {error || 'Analysis failed. Check the backend logs.'}
          </div>
        )}

        {/* Results */}
        {status === 'done' && result && (
          <>
            <div className="mt-6 flex justify-end">
              <a
                href={`${API_BASE}/report/pdf`}
                onClick={async (e) => {
                  e.preventDefault()
                  const res = await fetch(`${API_BASE}/report/pdf`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ ticker }),
                  })
                  const blob = await res.blob()
                  const url = URL.createObjectURL(blob)
                  const a = document.createElement('a')
                  a.href = url
                  a.download = `${ticker}_equity_research.pdf`
                  a.click()
                  URL.revokeObjectURL(url)
                }}
                className="flex items-center gap-2 px-4 py-2 text-sm font-medium text-teal-400 bg-teal-400/10 border border-teal-400/20 rounded-lg hover:bg-teal-400/20 transition-colors"
              >
                <span>⬇</span> Download PDF Report
              </a>
            </div>
            <MetricCards result={result} ticker={ticker} />
            <AnalystTrace result={result} />
            <ResultTabs result={result} ticker={ticker} />
          </>
        )}

        {/* Landing State */}
        {status === 'idle' && (
          <div className="mt-16 text-center">
            <p className="text-slate-500 text-sm">
              Enter a ticker to generate a full equity research report.
            </p>
            <div className="mt-4 flex gap-2 justify-center">
              {['AAPL', 'MSFT', 'NVDA', 'GS', 'JPM'].map((t) => (
                <button
                  key={t}
                  onClick={() => runAnalysis(t)}
                  className="px-3 py-1.5 text-xs font-mono text-teal-400 bg-teal-400/5 border border-teal-400/20 rounded hover:bg-teal-400/10 transition-colors"
                >
                  {t}
                </button>
              ))}
            </div>
          </div>
        )}
      </main>
    </div>
  )
}