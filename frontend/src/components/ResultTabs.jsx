import React, { useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { FileText, BarChart3, DollarSign, Building2, Download } from 'lucide-react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell,
} from 'recharts'
import MonteCarloPanel from './MonteCarloPanel'

const TABS = [
  { id: 'report', label: 'Research Report', icon: FileText },
  { id: 'financials', label: 'Financials', icon: BarChart3 },
  { id: 'dcf', label: 'DCF Valuation', icon: DollarSign },
  { id: 'comps', label: 'Comps Analysis', icon: Building2 },
]

function DataTable({ data }) {
  if (!data || !data.columns) return <p className="text-slate-500 text-sm">No data available.</p>
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-navy-700">
            <th className="py-2 px-3 text-left text-xs text-slate-500 font-medium">Period</th>
            {data.columns.map((col) => (
              <th key={col} className="py-2 px-3 text-right text-xs text-slate-500 font-medium truncate max-w-[140px]">
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.index.map((idx, i) => (
            <tr key={idx} className="border-b border-navy-700/50 hover:bg-navy-700/30">
              <td className="py-2 px-3 font-mono text-xs text-teal-400">{idx}</td>
              {data.data[i].map((val, j) => (
                <td key={j} className="py-2 px-3 text-right font-mono text-xs text-slate-300">
                  {typeof val === 'number'
                    ? val.toLocaleString(undefined, { maximumFractionDigits: 0 })
                    : val}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function ReportTab({ result, ticker }) {
  const report = result?.report || 'Report not generated.'
  const blob = new Blob([report], { type: 'text/markdown' })
  const url = URL.createObjectURL(blob)

  return (
    <div>
      <div className="flex justify-end mb-4">
        <a
          href={url}
          download={`${ticker}_research_report.md`}
          className="flex items-center gap-2 px-3 py-1.5 text-xs bg-teal-400/10 text-teal-400 border border-teal-400/20 rounded hover:bg-teal-400/20 transition-colors"
        >
          <Download className="w-3 h-3" /> Download .md
        </a>
      </div>
      <article className="prose prose-invert prose-sm max-w-none prose-headings:text-teal-400 prose-a:text-teal-400 prose-strong:text-white prose-td:text-slate-300 prose-th:text-slate-400">
        <ReactMarkdown>{report}</ReactMarkdown>
      </article>
    </div>
  )
}

function FinancialsTab({ result }) {
  const sections = [
    { title: 'Income Statement (Historical)', key: 'income_statement' },
    { title: 'Balance Sheet (Historical)', key: 'balance_sheet' },
    { title: 'Cash Flow (Historical)', key: 'cash_flow' },
    { title: 'Projected Income Statement', key: 'projected_income' },
    { title: 'Projected Free Cash Flow', key: 'projected_fcf' },
  ]

  return (
    <div className="space-y-8">
      {sections.map((s) => (
        <div key={s.key}>
          <h3 className="text-sm font-semibold text-white mb-3">{s.title}</h3>
          <div className="rounded-lg bg-navy-900/50 border border-navy-700 p-4">
            <DataTable data={result?.[s.key]} />
          </div>
        </div>
      ))}
    </div>
  )
}

function DCFTab({ result }) {
  const dcf = result?.dcf || {}
  const assumptions = result?.assumptions || {}
  const reflection = result?.projection_reflection || {}

  const scenarioData = [
    { name: 'Bear', price: dcf.bear_price || 0, fill: '#ef4444' },
    { name: 'Base', price: dcf.base_price || 0, fill: '#17c3b2' },
    { name: 'Bull', price: dcf.bull_price || 0, fill: '#10b981' },
  ]

  return (
    <div className="space-y-8">
      {/* Key metrics */}
      <div className="grid grid-cols-3 gap-4">
        {[
          ['Enterprise Value', dcf.enterprise_value],
          ['Equity Value', dcf.equity_value],
          ['WACC', dcf.wacc],
        ].map(([label, val]) => (
          <div key={label} className="rounded-lg bg-navy-900/50 border border-navy-700 p-4 text-center">
            <div className="text-xs text-slate-500 mb-1">{label}</div>
            <div className="text-lg font-bold font-mono text-white">
              {label === 'WACC'
                ? `${((val || 0) * 100).toFixed(2)}%`
                : `$${(val || 0).toLocaleString(undefined, { maximumFractionDigits: 0 })}`}
            </div>
          </div>
        ))}
      </div>

      {/* Scenario chart */}
      <div className="rounded-lg bg-navy-900/50 border border-navy-700 p-6">
        <h3 className="text-sm font-semibold text-white mb-4">Scenario Analysis</h3>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={scenarioData} barSize={60}>
            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
            <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 12 }} />
            <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} tickFormatter={(v) => `$${v.toFixed(0)}`} />
            <Tooltip
              contentStyle={{ background: '#111827', border: '1px solid #1e293b', borderRadius: 8 }}
              labelStyle={{ color: '#fff' }}
              formatter={(v) => [`$${Number(v).toFixed(2)}`, 'Implied Price']}
            />
            <Bar dataKey="price">
              {scenarioData.map((entry, i) => (
                <Cell key={i} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {/* Monte Carlo distribution (only when the backend returns it) */}
      <MonteCarloPanel result={result} />

      {/* Assumptions */}
      <div className="rounded-lg bg-navy-900/50 border border-navy-700 p-4">
        <h3 className="text-sm font-semibold text-white mb-3">Projection Assumptions</h3>
        <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
          {Object.entries(assumptions).map(([k, v]) => (
            <div key={k} className="flex justify-between text-xs py-1.5 px-2 bg-navy-800 rounded">
              <span className="text-slate-500">{k.replace(/_/g, ' ')}</span>
              <span className="font-mono text-white">
                {typeof v === 'number' ? (v < 1 ? `${(v * 100).toFixed(1)}%` : v.toFixed(2)) : v}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Reflection warnings */}
      {reflection?.issues?.length > 0 && (
        <div className="rounded-lg bg-amber-500/10 border border-amber-500/30 p-4">
          <h3 className="text-sm font-semibold text-amber-400 mb-2">Agent Self-Reflection Flags</h3>
          {reflection.issues.map((issue, i) => (
            <p key={i} className="text-xs text-amber-300/80 mb-1">⚠ {issue}</p>
          ))}
        </div>
      )}
    </div>
  )
}

function CompsTab({ result }) {
  const comps = result?.comps_table
  const compsVal = result?.comps_valuation || {}

  return (
    <div className="space-y-8">
      <div>
        <h3 className="text-sm font-semibold text-white mb-3">Comparable Companies</h3>
        <div className="rounded-lg bg-navy-900/50 border border-navy-700 p-4">
          <DataTable data={comps} />
        </div>
      </div>

      {Object.keys(compsVal).filter((k) => k !== 'median_multiples').length > 0 && (
        <div>
          <h3 className="text-sm font-semibold text-white mb-3">Comps-Implied Valuation</h3>
          <div className="grid grid-cols-3 gap-4">
            {Object.entries(compsVal)
              .filter(([k]) => k !== 'median_multiples')
              .map(([method, price]) => (
                <div key={method} className="rounded-lg bg-navy-900/50 border border-navy-700 p-4 text-center">
                  <div className="text-xs text-slate-500 mb-1">
                    {method.replace(/_/g, ' ').replace('implied price', '')}
                  </div>
                  <div className="text-lg font-bold font-mono text-teal-400">
                    {price != null ? `$${Number(price).toFixed(2)}` : '-'}
                  </div>
                </div>
              ))}
          </div>
        </div>
      )}
    </div>
  )
}

export default function ResultTabs({ result, ticker }) {
  const [activeTab, setActiveTab] = useState('report')

  const panels = {
    report: <ReportTab result={result} ticker={ticker} />,
    financials: <FinancialsTab result={result} />,
    dcf: <DCFTab result={result} />,
    comps: <CompsTab result={result} />,
  }

  return (
    <div className="mt-8">
      {/* Tab bar */}
      <div className="flex gap-1 border-b border-navy-700 mb-6">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`flex items-center gap-2 px-4 py-2.5 text-sm font-medium transition-colors border-b-2 -mb-px ${
              activeTab === tab.id
                ? 'border-teal-400 text-teal-400'
                : 'border-transparent text-slate-500 hover:text-slate-300'
            }`}
          >
            <tab.icon className="w-4 h-4" />
            {tab.label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      <div>{panels[activeTab]}</div>
    </div>
  )
}