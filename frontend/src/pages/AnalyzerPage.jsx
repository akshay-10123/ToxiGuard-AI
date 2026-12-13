import { useState } from 'react'
import { AlertCircle, Loader2, Send, Sparkles } from 'lucide-react'
import { PredictionBadge } from '../components/PredictionBadge'
import { extractApiError, toxiguardApi } from '../services/api'

const LANGUAGE_OPTIONS = [
  'auto',
  'English',
  'Hindi',
  'Kannada',
  'Roman Hindi',
  'Roman Kannada',
  'Hindi-English Code-Mixed',
  'Kannada-English Code-Mixed',
]

const SAMPLE_INPUTS = [
  { label: 'English', text: 'Your behavior is disgusting' },
  { label: 'Hindi', text: 'तुम बहुत बुरे हो' },
  { label: 'Roman Hindi', text: 'Tum bahut bure ho' },
  { label: 'Kannada', text: 'ನೀನು ತುಂಬಾ ಕೆಟ್ಟವನು' },
  { label: 'Roman Kannada', text: 'Neenu tumba kettavanu' },
  { label: 'Code-Mixed', text: 'Yaar tum bahut stupid ho' },
]

export function AnalyzerPage({ onExplainText }) {
  const [text, setText] = useState('')
  const [language, setLanguage] = useState('auto')
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  async function handleAnalyze(e) {
    e.preventDefault()
    if (!text.trim()) {
      setError({ message: 'Please enter a comment to analyze.' })
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await toxiguardApi.predictComment(text, language)
      setResult(res)
    } catch (err) {
      setError(extractApiError(err))
      setResult(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          Comment Analyzer
        </h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Classify English, Hindi, Kannada, Romanized, and Code-Mixed comments using unified XLM-RoBERTa Base.
        </p>
      </div>

      <form
        onSubmit={handleAnalyze}
        className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="comment-input" className="text-sm font-semibold text-slate-800 dark:text-slate-200">
            Comment Text
          </label>
          <span className="text-xs text-slate-400">{text.length} / 5000 chars</span>
        </div>

        <textarea
          id="comment-input"
          rows={5}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Type or paste a comment in English, हिन्दी, ಕನ್ನಡ, Roman Hindi, Roman Kannada, or Code-Mixed..."
          className="w-full rounded-xl border border-slate-300 bg-slate-50 p-4 text-sm text-slate-900 outline-none transition focus:border-indigo-500 focus:bg-white focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:focus:border-indigo-400"
        />

        <div className="mt-3 flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">Quick examples:</span>
          {SAMPLE_INPUTS.map((sample) => (
            <button
              key={sample.label}
              type="button"
              onClick={() => {
                setText(sample.text)
                setLanguage('auto')
              }}
              className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-indigo-600 dark:hover:text-indigo-300"
            >
              {sample.label}
            </button>
          ))}
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-4 border-t border-slate-100 pt-4 dark:border-slate-800">
          <div className="flex items-center gap-3">
            <label htmlFor="language-select" className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Language Mode
            </label>
            <select
              id="language-select"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              className="rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
            >
              {LANGUAGE_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>
                  {opt === 'auto' ? 'Auto-Detect Language' : opt}
                </option>
              ))}
            </select>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            {loading ? 'Analyzing...' : 'Analyze Comment'}
          </button>
        </div>
      </form>

      {error && (
        <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600 dark:text-rose-400" />
          <div>
            <p className="font-semibold">Analysis Error</p>
            <p className="mt-0.5 text-xs opacity-90">{error.message}</p>
          </div>
        </div>
      )}

      {result && (
        <div className="animate-fade-slide rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <PredictionBadge label={result.prediction} />
              <span className="text-sm text-slate-500 dark:text-slate-400">
                Detected: <strong className="text-slate-800 dark:text-slate-200">{result.language}</strong> ({result.script} script)
              </span>
              {result.is_uncertain && (
                <span className="rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-950/70 dark:text-amber-300">
                  Uncertain Language ID
                </span>
              )}
            </div>

            <button
              type="button"
              onClick={() => onExplainText(result.preprocessed_text || text, result.language)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-200 bg-indigo-50 px-3.5 py-2 text-xs font-semibold text-indigo-700 transition hover:bg-indigo-100 dark:border-indigo-800 dark:bg-indigo-950/60 dark:text-indigo-300"
            >
              <Sparkles className="h-3.5 w-3.5" /> Explain with Integrated Gradients
            </button>
          </div>

          <div className="mt-6 grid grid-cols-1 gap-6 md:grid-cols-3">
            <div className="rounded-xl bg-slate-50 p-4 dark:bg-slate-950">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Model Confidence
              </p>
              <p className="mt-2 text-3xl font-bold text-slate-900 dark:text-white">
                {(result.confidence * 100).toFixed(2)}%
              </p>
            </div>

            <div className="space-y-3 rounded-xl bg-slate-50 p-4 dark:bg-slate-950 md:col-span-2">
              <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
                Class Probability Distribution
              </p>

              <div>
                <div className="mb-1 flex justify-between text-xs font-medium">
                  <span className="text-rose-600 dark:text-rose-400">Toxic</span>
                  <span className="font-mono">{(result.probabilities.toxic * 100).toFixed(2)}%</span>
                </div>
                <div className="h-2.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-rose-500 transition-all duration-500"
                    style={{ width: `${Math.min(100, result.probabilities.toxic * 100)}%` }}
                  />
                </div>
              </div>

              <div>
                <div className="mb-1 flex justify-between text-xs font-medium">
                  <span className="text-emerald-600 dark:text-emerald-400">Non-toxic</span>
                  <span className="font-mono">{(result.probabilities.non_toxic * 100).toFixed(2)}%</span>
                </div>
                <div className="h-2.5 overflow-hidden rounded-full bg-slate-200 dark:bg-slate-800">
                  <div
                    className="h-full rounded-full bg-emerald-500 transition-all duration-500"
                    style={{ width: `${Math.min(100, result.probabilities.non_toxic * 100)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
