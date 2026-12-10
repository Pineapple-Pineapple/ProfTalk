"""Structured-question eval: tool-use agent vs. the classic intent pipeline.

Each question has a reference answer computed here with plain pandas, independently of the agent's
SQL tables. A response passes if it names an accepted answer (professor name or course code), or
for numeric questions states the number within tolerance. Calls the Anthropic API (costs money):

    python -m bench.agent_eval                 # all questions, agent + classic
    python -m bench.agent_eval --only 1,2 --no-classic
"""

import argparse
import asyncio
import json
import pathlib
import re
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "bench" / "results"
# List prices, $ per million tokens (5-minute cache writes are 1.25x input). Haiku 5.5: prompts <= 100K tokens.
PRICES = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.5},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}
PRICE = PRICES["claude-opus-5-5"]


def load():
    from api import logic
    from api.query import ARTIFACTS_DIR, RECENCY_YEARS
    raw = pd.read_csv(ARTIFACTS_DIR / "professors.csv")
    profs = logic.merge_duplicate_profs(raw)
    profs["name"] = profs["first_name"].str.strip() + " " + profs["last_name"].str.strip()
    raw["name"] = raw["first_name"].str.strip() + " " + raw["last_name"].str.strip()
    keep = dict(zip(profs["name"], profs["prof_id"]))
    remap = {p: keep[n] for p, n in zip(raw["prof_id"], raw["name"]) if n in keep}
    rv = pd.read_csv(ARTIFACTS_DIR / "reviews.csv")
    rv["prof_id"] = rv["prof_id"].map(lambda p: remap.get(p, p))
    rv = rv[rv["prof_id"].isin(set(profs["prof_id"]))]
    rv["date"] = pd.to_datetime(rv["date"].str.replace(" UTC", "", regex=False), errors="coerce", utc=True)
    rv["recent"] = rv["date"] >= pd.Timestamp.now(tz="UTC") - pd.DateOffset(years=RECENCY_YEARS)
    rv["prefix"] = rv["course_code"].str.split().str[0]
    rv["level"] = rv["course_code"].str.extract(r"\s(\d)", expand=False)
    return profs, rv


def name_of(profs, pid):
    return profs.loc[profs["prof_id"] == pid, "name"].iloc[0]


def only_prefix_profs(profs, rv, prefix, min_ratings=20):
    rec = rv[rv["recent"] & rv["course_code"].notna()]
    share = rec.groupby("prof_id")["prefix"].apply(lambda s: (s == prefix).mean())
    ids = set(share[share == 1.0].index)
    return profs[profs["prof_id"].isin(ids) & (profs["rmp_num_ratings"] >= min_ratings)]


def questions(profs, rv):
    """(id, question, kind, accepted answers or number, tolerance)"""
    qs = []

    se_only = only_prefix_profs(profs, rv, "SFWRENG")
    by_rmp = se_only.sort_values("rmp_avg_difficulty", ascending=False)["name"].iloc[0]
    rev_diff = rv[rv["prof_id"].isin(se_only["prof_id"])].groupby("prof_id")["difficulty_rating"].mean()
    by_reviews = name_of(profs, rev_diff.idxmax())
    qs.append(("hardest software engineering only prof", "names", {by_rmp, by_reviews}))

    com_only = only_prefix_profs(profs, rv, "COMMERCE")
    qs.append(("Who's the highest rated professor who only teaches commerce courses? At least 20 ratings.",
               "names", {com_only.sort_values("rmp_avg_rating", ascending=False)["name"].iloc[0]}))

    qs.append(("Which professor has the most ratings on RateMyProfessors?", "names",
               {profs.sort_values("rmp_num_ratings", ascending=False)["name"].iloc[0]}))

    n_2aa4 = rv[rv["course_code"] == "SFWRENG 2AA4"]["prof_id"].nunique()
    qs.append(("How many different professors have reviews for SFWRENG 2AA4?", "number", n_2aa4, 0))

    nc = rv[rv["course_code"].notna()].groupby("prof_id")["course_code"].nunique()
    top = nc.max()
    qs.append(("Which professor has reviews in the most different courses?", "names",
               {name_of(profs, p) for p in nc[nc == top].index}))

    m1 = rv[(rv["prefix"] == "MATH") & (rv["level"] == "1")].groupby("course_code")["difficulty_rating"].agg(["mean", "size"])
    m1 = m1[m1["size"] >= 20]
    qs.append(("Which first-year MATH course has the highest average review difficulty? Only courses with 20+ reviews.",
               "names", {m1["mean"].idxmax()}))

    za = rv[rv["course_code"] == "MATH 1ZA3"].groupby("prof_id")["difficulty_rating"].agg(["mean", "size"])
    za = za[za["size"] >= 10]
    qs.append(("Who is the easiest professor for MATH 1ZA3, counting only professors with at least 10 reviews in that course?",
               "names", {name_of(profs, za["mean"].idxmin())}))

    curve = rv[rv["comment"].fillna("").str.contains(r"\bcurve", case=False, regex=True)].groupby("prof_id").size()
    qs.append(("Which professor's reviews mention a curve the most times?", "names",
               {name_of(profs, curve.idxmax())}))

    md = rv[rv["course_code"] == "COMPSCI 1MD3"]["difficulty_rating"].mean()
    qs.append(("What is the average difficulty rating students gave COMPSCI 1MD3?", "number", round(md, 2), 0.06))

    y25 = rv[rv["date"].dt.year == 2025].groupby("prof_id").size()
    qs.append(("Which professor got the most reviews in 2025?", "names", {name_of(profs, y25.idxmax())}))

    s4 = rv[(rv["prefix"] == "SFWRENG") & (rv["level"] == "4")].groupby("course_code")["difficulty_rating"].agg(["mean", "size"])
    s4 = s4[s4["size"] >= 10]
    qs.append(("What's the hardest 4th year software engineering course? Only courses with at least 10 reviews.",
               "names", {s4["mean"].idxmax()}))

    mc = rv[rv["course_code"].notna()].groupby("course_code").size()
    qs.append(("Which course has the most reviews overall?", "names", {mc.idxmax()}))

    rec = rv[rv["recent"] & rv["prefix"].isin(["COMPSCI", "MATH"])]
    both = rec.groupby("prof_id")["prefix"].nunique()
    both_ids = set(both[both == 2].index)
    ok = profs[profs["prof_id"].isin(both_ids) & (profs["rmp_avg_rating"] > 4) & (profs["rmp_num_ratings"] >= 20)]
    qs.append(("Name a professor rated above 4 who has recently taught both COMPSCI and MATH courses (20+ ratings).",
               *(("any_name", set(ok["name"])) if len(ok) else ("none", set()))))

    hard_good = profs[(profs["rmp_num_ratings"] >= 20) & (profs["rmp_avg_difficulty"] >= 4.0)]
    qs.append(("Among professors with difficulty of 4 or higher (20+ ratings), who has the best overall rating?",
               "names", {hard_good.sort_values("rmp_avg_rating", ascending=False)["name"].iloc[0]}))
    return qs


def grade(answer: str, kind: str, expected, tol=0) -> bool:
    a = answer.lower()
    if kind == "none":  # no professor qualifies: pass if the answer says so instead of naming one
        return bool(re.search(r"\b(no one|nobody|no professor|none|couldn't find|could not find|"
                              r"no (?:current )?(?:professor|prof)s?\b|doesn't exist|there isn't|there are no)", a))
    if kind in ("names", "any_name"):
        return any(str(e).lower() in a for e in expected)
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))]
    return any(abs(n - float(expected)) <= tol for n in nums)


def grade_headline(answer: str, kind: str, expected, tol=0) -> bool:
    """Stricter: the correct answer must be in the first line. The lenient grade passes an answer that leads with
    the wrong professor and mentions the right one later as a runner-up."""
    return grade(answer.strip().split("\n")[0], kind, expected, tol)


def cost(u: dict) -> float:
    return (u.get("input_tokens", 0) * PRICE["input"] + u.get("output_tokens", 0) * PRICE["output"]
            + u.get("cache_read_input_tokens", 0) * PRICE["cache_read"]
            + u.get("cache_creation_input_tokens", 0) * PRICE["cache_write"]) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated 1-based question numbers")
    ap.add_argument("--no-classic", action="store_true")
    ap.add_argument("--model", help="agent model (default: settings.yaml agent_model); results go to agent_eval_<model>.json")
    ap.add_argument("--effort", help="agent effort (default: settings.yaml agent_effort)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    import api.query as q
    profs, rv = load()
    qs = questions(profs, rv)
    agent = q._agent()
    if args.model:
        agent.model = args.model
        agent.fallbacks = agent.fallbacks and not args.model.startswith("claude-haiku")
    if args.effort:
        agent.effort = args.effort
    global PRICE
    PRICE = PRICES[agent.model]
    pick = [int(i) for i in args.only.split(",")] if args.only else range(1, len(qs) + 1)

    rows = []
    for i in pick:
        question, kind, expected, *tol = qs[i - 1]
        tol = tol[0] if tol else 0
        r = agent.answer(question)
        row = {"id": i, "question": question, "expected": sorted(map(str, expected)) if isinstance(expected, set) else expected,
               "agent_pass": grade(r.answer, kind, expected, tol),
               "agent_headline_pass": grade_headline(r.answer, kind, expected, tol), "agent_answer": r.answer,
               "agent_tools": [c["tool"] for c in r.tool_calls], "agent_seconds": r.seconds,
               "agent_cost": round(cost(r.usage), 4), "agent_usage": r.usage}
        if not args.no_classic:
            q.QUERY_MODE = "classic"
            t = time.time()
            c = asyncio.run(q.query(q.QueryRequest(query=question)))
            q.QUERY_MODE = "agent"
            row.update(classic_pass=grade(c.get("answer", ""), kind, expected, tol),
                       classic_answer=c.get("answer", ""), classic_seconds=round(time.time() - t, 2))
        rows.append(row)
        print(f"[{i}] agent {'PASS' if row['agent_pass'] else 'fail'}"
              + (f" | classic {'PASS' if row.get('classic_pass') else 'fail'}" if "classic_pass" in row else "")
              + f" | {row['agent_seconds']}s ${row['agent_cost']} | expected {row['expected']}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("agent_eval.json" if not args.model else f"agent_eval_{args.model}.json")
    if args.only and path.exists():
        old = [r for r in json.loads(path.read_text()) if r["id"] not in set(pick)]
        rows = sorted(old + rows, key=lambda r: r["id"])
    path.write_text(json.dumps(rows, indent=1))
    n = len(rows)
    a = sum(r["agent_pass"] for r in rows)
    line = f"agent {a}/{n} (answer in the first line: {sum(r.get('agent_headline_pass', False) for r in rows)}/{n})"
    if all("classic_pass" in r for r in rows):
        line += f", classic {sum(r['classic_pass'] for r in rows)}/{n}"
    line += (f"; agent avg {sum(r['agent_seconds'] for r in rows) / n:.1f}s, "
             f"${sum(r['agent_cost'] for r in rows) / n:.3f} per question")
    print(line)


if __name__ == "__main__":
    main()
