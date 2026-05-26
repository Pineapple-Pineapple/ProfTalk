#!/usr/bin/env python3
import argparse
import requests

BASE = "http://localhost:8000/api/query"

QUESTIONS = [
    # Lookup — course
    ("who teaches COMPSCI 2XC3?",                                   "lookup/course-full"),
    ("who teaches COMPSCI 2SD3?",                                   "lookup/course-full"),
    ("who teaches 2SD3?",                                           "lookup/course-partial"),
    ("what is 2LC3 like?",                                          "lookup/course-info"),

    # Professor — single
    ("tell me about Janicki",                                       "prof/single"),
    ("is Karakostas good?",                                         "prof/single"),
    ("tell me about Emil Sekerinski",                               "prof/single"),
    ("is Emil a bad prof?",                                         "prof/single"),

    # Professor — disambiguation
    ("is prof Chen good?",                                          "prof/disambig"),

    # Semantic — teaching
    ("who explains things clearly in computer science?",            "semantic/teaching"),
    ("who is patient with struggling students in math?",            "semantic/teaching"),
    ("who is good for second year CS?",                             "semantic/teaching"),

    # Semantic — grading
    ("is attendance mandatory in any CS courses?",                  "semantic/grading"),

    # Semantic — entity
    ("what makes calccheck so hard?",                               "semantic/entity"),
    ("why is COMPSCI 2LC3 so bad?",                                 "semantic/entity"),

    # Semantic — prof+course
    ("is Kahl good for 2LC3?",                                      "semantic/prof+course"),

    # Semantic — course-specific
    ("what class do people not like Emil for?",                     "semantic/prof-course"),

    # Temporal
    ("what do recent reviews say about Sekerinski?",                "temporal/recency"),
    ("have opinions of Janicki changed over time?",                 "temporal/trend"),

    # Ranking
    ("who has the highest rating in CS?",                           "ranking/top"),
    ("who is the easiest marker in CS?",                            "ranking/difficulty"),
    ("who has the most reviews in math?",                           "ranking/count"),

    # Negative ranking
    ("who should I avoid in engineering?",                          "ranking/bottom"),
    ("who has the worst reviews in computer science?",              "ranking/bottom"),

    # Comparison
    ("who is better, Kahl or Sekerinski?",                          "comparison"),

    # Off-topic
    ("how do I make cookies?",                                      "off-topic/unrelated"),
    ("who is the best prof at Waterloo?",                           "off-topic/wrong-school"),
]


def run(questions: list):
    for q, category in questions:
        r = requests.post(BASE, json={"query": q}, timeout=30)
        data = r.json()
        kind = data.get("kind")
        answer = data.get("answer", "")[:120].replace("\n", " ")
        profs = [p["name"] for p in data.get("professors", [])]
        disambig = [p["name"] for p in data.get("disambig_options", [])]
        print(f"\n[{category}] {q}")
        print(f"  kind={kind}")
        print(f"  answer={answer!r}")
        if profs:
            print(f"  profs={profs}")
        if disambig:
            print(f"  disambig={disambig}")
    print(f"\n--- {len(questions)} question(s) run ---")


def main():
    parser = argparse.ArgumentParser(description="ProfTalk API test runner")
    parser.add_argument(
        "-c", "--category",
        help="Comma-separated category filters (prefix match). E.g. 'lookup', 'semantic,ranking', 'prof/single'",
    )
    parser.add_argument(
        "-q", "--query",
        help="Filter questions containing this substring (case-insensitive). E.g. 'Emil'",
    )
    parser.add_argument(
        "-l", "--list",
        action="store_true",
        help="List all available categories and question counts",
    )
    args = parser.parse_args()

    if args.list:
        from collections import Counter
        counts = Counter(c for _, c in QUESTIONS)
        # Also show top-level groups
        groups = Counter(c.split("/")[0] for _, c in QUESTIONS)
        print("Categories:")
        for cat in sorted(counts):
            print(f"  {cat} ({counts[cat]})")
        print("\nTop-level groups:")
        for grp in sorted(groups):
            print(f"  {grp} ({groups[grp]})")
        return

    questions = QUESTIONS

    if args.category:
        filters = [f.strip() for f in args.category.split(",")]
        questions = [
            (q, c) for q, c in questions
            if any(c == f or c.startswith(f + "/") for f in filters)
        ]
        if not questions:
            print(f"No questions match category: {args.category!r}")
            print("Run with --list to see available categories.")
            return

    if args.query:
        questions = [(q, c) for q, c in questions if args.query.lower() in q.lower()]
        if not questions:
            print(f"No questions match query: {args.query!r}")
            return

    run(questions)


if __name__ == "__main__":
    main()
