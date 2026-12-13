import { useState } from 'react'
import { Sidebar } from './components/Sidebar'
import { StatusBanner } from './components/StatusBanner'
import { useBackendHealth } from './hooks/useBackendHealth'
import { useTheme } from './hooks/useTheme'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { AnalyzerPage } from './pages/AnalyzerPage'
import { DashboardPage } from './pages/DashboardPage'
import { ExplainableAIPage } from './pages/ExplainableAIPage'
import { HistoryPage } from './pages/HistoryPage'

export default function App() {
  const [activePage, setActivePage] = useState('dashboard')
  const [explainDraft, setExplainDraft] = useState({ text: '', language: 'auto' })
  const { theme, toggleTheme } = useTheme()
  const { health, error: healthError, refreshHealth } = useBackendHealth()

  function handleExplainFromAnywhere(text, language = 'auto') {
    setExplainDraft({ text, language })
    setActivePage('explain')
  }

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 lg:flex-row">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        theme={theme}
        onToggleTheme={toggleTheme}
        health={health}
      />

      <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-8 lg:px-10">
        <div className="mx-auto max-w-6xl">
          <StatusBanner health={health} healthError={healthError} onRetry={refreshHealth} />

          {activePage === 'dashboard' && (
            <DashboardPage onNavigate={setActivePage} onExplainText={handleExplainFromAnywhere} />
          )}
          {activePage === 'analyzer' && (
            <AnalyzerPage onExplainText={handleExplainFromAnywhere} />
          )}
          {activePage === 'explain' && (
            <ExplainableAIPage
              initialText={explainDraft.text}
              initialLanguage={explainDraft.language}
            />
          )}
          {activePage === 'analytics' && <AnalyticsPage />}
          {activePage === 'history' && (
            <HistoryPage onExplainText={handleExplainFromAnywhere} />
          )}
        </div>
      </main>
    </div>
  )
}
