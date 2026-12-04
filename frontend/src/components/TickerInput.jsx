import React, { useState } from 'react'
import { Search, Loader2 } from 'lucide-react'

export default function TickerInput({ onSubmit, isLoading }) {
  const [value, setValue] = useState('')

  const handleSubmit = (e) => {
    e.preventDefault()
    if (value.trim() && !isLoading) onSubmit(value)
  }

  return (
    <form onSubmit={handleSubmit} className="flex gap-3 items-center">
      <div className="relative flex-1 max-w-md">
        <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
        <input
          type="text"
          value={value}
          onChange={(e) => setValue(e.target.value.toUpperCase())}
          placeholder="Enter ticker (e.g. AAPL)"
          maxLength={10}
          className="w-full pl-10 pr-4 py-3 bg-navy-800 border border-navy-700 rounded-lg text-white font-mono text-sm placeholder:text-slate-500 focus:outline-none focus:border-teal-400/50 focus:ring-1 focus:ring-teal-400/20 transition-colors"
        />
      </div>
      <button
        type="submit"
        disabled={isLoading || !value.trim()}
        className="px-6 py-3 bg-teal-400 text-navy-900 font-semibold text-sm rounded-lg hover:bg-teal-400/90 disabled:opacity-40 disabled:cursor-not-allowed transition-all flex items-center gap-2"
      >
        {isLoading ? (
          <>
            <Loader2 className="w-4 h-4 animate-spin" />
            Analyzing...
          </>
        ) : (
          'Run Analysis'
        )}
      </button>
    </form>
  )
}