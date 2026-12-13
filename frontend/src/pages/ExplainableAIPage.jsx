import { useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, Loader2, ShieldCheck, Sparkles } from 'lucide-react'
import { AttributionBarChart } from '../charts/ToxicityCharts'
import { PredictionBadge } from '../components/PredictionBadge'
import { extractApiError, toxiguardApi } from '../services/api'

export function ExplainableAIPage({ initialText = '', initialLanguage = 'auto' }) {
  const [text, setText] = useState(initialText || 'You are a stupid person.')
  const [language, setLanguage] = useState(initialLanguage || 'auto')
  const [loading, setLoading] = useState(false)
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (initialText) {
      setText(initialText)
      setLanguage(initialLanguage || 'auto')
    }
  }, [initialText, initialLanguage])

  async function handleExplain(e) {
    e.preventDefault()
    if (!text.trim()) {
      setError({ message: 'Please enter a comment to explain.' })
      return
    }
    setLoading(true)
    setError(null)
    try {
      const res = await toxiguardApi.explainComment(text, language)
      setData(res)
    } catch (err) {
      setError(extractApiError(err))
      setData(null)
    } finally {
      setLoading(false)
    }
  }

  function tokenStyle(item) {
    const intensity = Math.min(0.85, Math.max(0.12, Math.abs(item.normalized_score) * 0.8))
    if (item.score > 0) {
      return {
        backgroundColor: `rgba(225, 29, 72, ${intensity})`,
        color: intensity > 0.45 ? '#ffffff' : undefined,
      }
    }
    if (item.score < 0) {
      return {
        backgroundColor: `rgba(16, 185, 129, ${intensity})`,
        color: intensity > 0.45 ? '#ffffff' : undefined,
      }
    }
    return {}
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
          Explainable AI — Integrated Gradients
        </h2>
        <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
          Token-level attributions computed dynamically via Captum LayerIntegratedGradients and validated by perturbation tests.
        </p>
      </div>

      <form
        onSubmit={handleExplain}
        className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900"
      >
        <textarea
          rows={3}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Enter comment to inspect token-level influence..."
          className="w-full rounded-xl border border-slate-300 bg-slate-50 p-3.5 text-sm text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100"
        />
        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs text-slate-500 dark:text-slate-400">
            Subword SentencePiece tokens are aggregated into readable word spans.
          </span>
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-sm font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-60"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
            {loading ? 'Computing Attributions...' : 'Generate Explanation'}
          </button>
        </div>
      </form>

      {error && (
        <div className="flex items-start gap-3 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-900 dark:border-rose-900/50 dark:bg-rose-950/40 dark:text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{error.message}</span>
        </div>
      )}

      {data && (
        <div className="animate-fade-slide space-y-6">
          <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <PredictionBadge label={data.prediction} />
                <span className="text-sm text-slate-600 dark:text-slate-300">
                  Confidence: <strong>{(data.confidence * 100).toFixed(2)}%</strong>
                </span>
                <span className="text-xs text-slate-400">
                  {data.language} • {data.method}
                </span>
              </div>
              <div className="flex items-center gap-3 text-xs">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-rose-500" /> Pushes toward predicted class
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500" /> Counter-evidence
                </span>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950">
              <div className="flex flex-wrap gap-2 leading-relaxed">
                {(data.highlights || []).map((item, idx) => (
                  <span
                    key={`${item.word}-${idx}`}
                    style={tokenStyle(item)}
                    title={`Word: ${item.word} | IG Score: ${item.score} | Importance: ${item.importance}`}
                    className="rounded-lg border border-slate-200/70 px-2.5 py-1 text-sm font-medium text-slate-900 transition dark:border-slate-700/70 dark:text-slate-100"
                  >
                    {item.word}
                    <span className="ml-1.5 font-mono text-[10px] opacity-75">
                      {item.score >= 0 ? `+${item.score.toFixed(3)}` : item.score.toFixed(3)}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <h3 className="mb-3 text-sm font-semibold text-slate-900 dark:text-white">
                Token Importance Ranking
              </h3>
              <AttributionBarChart data={data.word_attributions || []} />
            </div>

            <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Perturbation Faithfulness Validation
                </h3>
                <ShieldCheck className="h-4 w-4 text-indigo-500" />
              </div>

              {data.validation && (
                <div className="rounded-xl bg-slate-50 p-4 text-xs dark:bg-slate-950">
                  <div className="flex items-center gap-2 font-semibold">
                    {data.validation.faithfulness_verified ? (
                      <>
                        <CheckCircle2 className="h-4 w-4 text-emerald-500" />
                        <span className="text-emerald-700 dark:text-emerald-400">
                          Faithfulness Verified by Token Deletion
                        </span>
                      </>
                    ) : (
                      <span className="text-amber-700 dark:text-amber-400">
                        Minimal Confidence Shift on Top-Token Deletion
                      </span>
                    )}
                  </div>
                  <div className="mt-3 grid grid-cols-2 gap-3 text-slate-600 dark:text-slate-300">
                    <div>
                      <span className="block text-[11px] text-slate-400">Original Prob</span>
                      <strong className="font-mono">{(data.validation.original_target_prob * 100).toFixed(2)}%</strong>
                    </div>
                    <div>
                      <span className="block text-[11px] text-slate-400">After Deletion Prob</span>
                      <strong className="font-mono">{(data.validation.perturbed_target_prob * 100).toFixed(2)}%</strong>
                    </div>
                    <div>
                      <span className="block text-[11px] text-slate-400">Confidence Drop</span>
                      <strong className="font-mono">{(data.validation.confidence_drop * 100).toFixed(2)}%</strong>
                    </div>
                    <div>
                      <span className="block text-[11px] text-slate-400">Tested Words</span>
                      <strong className="font-mono">{(data.validation.tested_words || []).join(', ') || 'None'}</strong>
                    </div>
                  </div>
                </div>
              )}

              <div className="max-h-56 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500 dark:border-slate-800">
                      <th className="py-2 pr-3">Word</th>
                      <th className="py-2 pr-3">Score</th>
                      <th className="py-2 pr-3">Importance</th>
                      <th className="py-2">Driver</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                    {(data.word_attributions || []).map((w, i) => (
                      <tr key={`${w.word}-${i}`}>
                        <td className="py-2 pr-3 font-medium">{w.word}</td>
                        <td className="py-2 pr-3 font-mono">{w.score.toFixed(4)}</td>
                        <td className="py-2 pr-3">{w.importance}</td>
                        <td className="py-2 capitalize">{w.direction.replace('_', '-')}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
