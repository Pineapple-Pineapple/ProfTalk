import { useState, useRef, useEffect } from 'react'
import './App.css'
import LandingView from './components/LandingView'
import AnswerView from './components/AnswerView'
import { queryProfTalk } from './api'

export default function App() {
  const [stage, setStage] = useState('landing')
  const [query, setQuery] = useState('')
  const [input, setInput] = useState('')
  const [result, setResult] = useState(null)
  const [resolvedProf, setResolvedProf] = useState(null)
  const [isLoading, setIsLoading] = useState(false)
  const inputRef = useRef(null)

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
        <div className="topbarR" />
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
        <span>Made by Pineapple-Pineapple on GitHub</span>
      </footer>
    </div>
  )
}
