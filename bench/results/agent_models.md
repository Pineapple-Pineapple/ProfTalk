# Which model should run the agent?

Same 14 structured questions as `agent_eval.md`, agent only, default effort (medium), run on 2026-12-10.
"Correct" is the original grade: the right answer appears anywhere in the response. "Leads with it" is
stricter: the right answer is in the first line, so a response that names the wrong professor first and
mentions the right one later as a runner-up fails.

| Model | Correct | Leads with it | Avg time | Avg cost / question |
|---|---|---|---|---|
| Claude Opus 5.5 | 14/14 | 14/14 | 13.2 s | $0.041 |
| **Claude Sonnet 5.5 (chosen)** | **14/14** | **14/14** | **5.0 s** | **$0.009** |
| Claude Haiku 5.5 | 14/14 | 12/14 | 5.4 s | $0.001 |

Haiku's two misses:

- Q1 "hardest software engineering only prof": it led with Emil Sekerinski (review-average difficulty 4.5
  over 12 reviews) and gave the reference answer, Sebastien Mosser, second. Arguable: it chose a different
  difficulty measure than the reference.
- Q2 "highest rated professor who only teaches commerce": it led with Anwar Husain (4.9, 32 ratings); the
  reference is Aadil Merali Juma (5.0, 311 ratings). A plain error.

**Decision:** the agent runs on Sonnet 5.5: no measured loss against Opus, 4.5x cheaper and 2.6x faster.
Haiku is 11x cheaper again but got the headline wrong on 2 of 14. With 14 questions, the Sonnet-Haiku gap
(14 vs 12) is not statistically solid on its own; the choice weighs a wrong answer shown to a student as
worse than 0.8 cents. The classic pipeline (intent and synthesis) keeps its current models.

Raw answers: `agent_eval.json` (Opus), `agent_eval_claude-sonnet-5-5.json`, `agent_eval_claude-haiku-5-5.json`.
Reproduce: `python -m bench.agent_eval --no-classic --model claude-sonnet-5-5` (about $0.13 for all 14).
