import { useState, useRef, useEffect } from 'react'
import './App.css'
import LandingView from './components/LandingView'
import AnswerView from './components/AnswerView'
import { queryProfTalk } from './api'

function MoonIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" />
    </svg>
  )
}

function SunIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none"
      stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41" />
    </svg>
  )
}

export default function App() {
  const [stage, setStage] = useState('landing')
  const [query, setQuery] = useState('')
  const [input, setInput] = useState('')
  const [result, setResult] = useState(null)
  const [resolvedProf, setResolvedProf] = useState(null)
  const [isLoading, setIsLoading] = useState(false)
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem('proftalk-theme') || 'light' }
    catch { return 'light' }
  })
  const inputRef = useRef(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try { localStorage.setItem('proftalk-theme', theme) } catch {}
  }, [theme])

  useEffect(() => {
    if (stage === 'landing' && inputRef.current) {
      const id = setTimeout(() => inputRef.current.focus(), 80)
      return () => clearTimeout(id)
    }
  }, [stage])

  async function handleAsk(text) {
    const t = (text || '').trim()
    if (!t) return
    setQuery(t)
    setInput('')
    setStage('answer')
    setIsLoading(true)
    setResult(null)
    setResolvedProf(null)
    try {
      const data = await queryProfTalk(t)
      setResult(data)
    } catch {
      setResult({ kind: 'error', answer: 'Something went wrong. Please try again.' })
    } finally {
      setIsLoading(false)
    }
  }

  async function handleDisambig(option) {
    setResolvedProf(option)
    setIsLoading(true)
    setResult(null)
    try {
      const data = await queryProfTalk(`Tell me about ${option.name} in ${option.department}`)
      setResult(data)
    } catch {
      setResult({ kind: 'error', answer: 'Something went wrong. Please try again.' })
    } finally {
      setIsLoading(false)
    }
  }

  function handleNew() {
    setQuery('')
    setResult(null)
    setResolvedProf(null)
    setStage('landing')
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbarL" />
        <div className="topbarR">
          <button
            className="themeToggle"
            onClick={() => setTheme(t => t === 'dark' ? 'light' : 'dark')}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
          >
            {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
          </button>
        </div>
      </header>

      <main className={`stage stage-${stage}`}>
        {stage === 'landing' && (
          <LandingView
            inputRef={inputRef}
            value={input}
            onChange={setInput}
            onSubmit={() => handleAsk(input)}
          />
        )}
        {stage === 'answer' && (
          <AnswerView
            query={query}
            result={result}
            resolvedProf={resolvedProf}
            isLoading={isLoading}
            onNew={handleNew}
            onDisambig={handleDisambig}
          />
        )}
      </main>

      <footer className="footbar">
        <span />
        <span>McMaster · RateMyProfessors data</span>
      </footer>
    </div>
  )
}
