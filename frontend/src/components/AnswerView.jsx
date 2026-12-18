import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function AnswerView({ query, result, resolvedProf, isLoading, onNew, onDisambig }) {
  return (
    <div className="answer">
      <div className="answerCore">
        <button className="backBtn" onClick={onNew}>
          <span className="backArr">←</span> Ask another question
        </button>

        <h2 className="qText">{query}</h2>

        {isLoading && (
          <div className="loading">
            <div className="loadingDots">
              <span /><span /><span />
            </div>
          </div>
        )}

        {!isLoading && result && (
          <>
            {resolvedProf && (
              <div className="resolveTrail">
                <span className="resolveStep">resolved to</span>
                <b>{resolvedProf.name}</b>
                <span className="resolveSep">·</span>
                <span className="resolveDept">{resolvedProf.department}</span>
              </div>
            )}
            {result.kind === 'disambig'
              ? <DisambigBlock result={result} onPick={onDisambig} />
              : <AnswerBlock result={result} />
            }
          </>
        )}

        <div className="answerFoot">
          <button className="footBtn" onClick={onNew}>
            <span className="footPlus">+</span> Ask another question
          </button>
        </div>
      </div>
    </div>
  )
}

function DisambigBlock({ result, onPick }) {
  return (
    <div className="block">
      <div className="blockKind">Resolve · pick one</div>
      <div className="blockText">{result.answer}</div>
      <div className="disambig">
        {result.disambig_options.map((opt, i) => (
          <button key={i} className="disambigRow" onClick={() => onPick(opt)}>
            <span className="dmName">{opt.name}</span>
            <span className="dmDept">{opt.department}</span>
            <span className="dmRt">{opt.rmp_rating?.toFixed(1)}★</span>
            <span className="dmN">{opt.rmp_num_ratings} reviews</span>
            <span className="dmArr">→</span>
          </button>
        ))}
      </div>
    </div>
  )
}

function AnswerBlock({ result }) {
  const kindLabel = { semantic: 'Answer', ranking: 'Ranking', lookup: 'Course', error: 'Error', limit: 'Daily limit' }[result.kind] ?? 'Answer'
  return (
    <div className="block">
      <div className={`blockKind${result.kind === 'error' ? ' warn' : ''}`}>{kindLabel}</div>
      <div className="blockText">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{result.answer}</ReactMarkdown>
      </div>
      {result.professors?.length > 0 && (
        <div className="profList">
          {result.professors.map((p, i) => (
            <div key={i} className="profItem">
              <span className="profItemName">{p.name}</span>
              <span className="profItemDept">{p.department}</span>
              {p.rmp_num_ratings != null && (
                <span className="profItemN">{p.rmp_num_ratings} reviews</span>
              )}
              {p.rmp_rating != null && (
                <span className="profItemRt">{Number(p.rmp_rating).toFixed(1)}★</span>
              )}
            </div>
          ))}
        </div>
      )}
      {result.questions_left != null && result.questions_left <= 3 && (
        <div className="questionsLeft">
          {result.questions_left === 0
            ? 'That was your last question for today.'
            : `${result.questions_left} ${result.questions_left === 1 ? 'question' : 'questions'} left today.`}
        </div>
      )}
    </div>
  )
}
