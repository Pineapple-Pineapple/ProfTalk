export default function LandingView({ inputRef, value, onChange, onSubmit }) {
  return (
    <div className="landing">
      <div className="landingCore">
        <h1 className="proftalk">ProfTalk</h1>
        <p className="tagline">Ask anything about a McMaster professor.</p>
        <form className="bigInput" onSubmit={(e) => { e.preventDefault(); onSubmit() }}>
          <input
            ref={inputRef}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            placeholder="Enter your question here"
          />
          <button type="submit" className="bigSubmit" aria-label="Ask">
            <span className="bigSubmitArr">→</span>
          </button>
        </form>
      </div>
    </div>
  )
}
