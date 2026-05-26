import json
import requests

BASE = "http://localhost:8000/api/query"

QUESTIONS = [
    # Lookup — course
    ("who teaches COMPSCI 2XC3?",               "lookup/course-full"),
    ("who teaches COMPSCI 2SD3?",               "lookup/course-full"),
    ("who teaches 2SD3?",                        "lookup/course-partial"),
    ("what is 2LC3 like?",                       "lookup/course-info"),

    # Lookup — professor
    ("tell me about Janicki",                    "prof/single"),
    ("is Karakostas good?",                      "prof/single"),
    ("tell me about Emil Sekerinski",            "prof/single"),
    ("is prof Chen good?",                       "prof/disambig"),

    # Semantic — teaching
    ("who explains things clearly in computer science?",          "semantic/teaching"),
    ("who is patient with struggling students in math?",          "semantic/teaching"),
    ("who is good for second year CS?",                           "semantic/teaching"),

    # Semantic — grading
    ("is attendance mandatory in any CS courses?",                "semantic/grading"),

    # Semantic — entity enrichment
    ("what makes calccheck so hard?",                             "semantic/entity"),
    ("why is COMPSCI 2LC3 so bad?",                              "semantic/entity"),

    # Semantic — prof+course combined
    ("is Kahl good for 2LC3?",                                   "semantic/prof+course"),

    # Ranking
    ("who has the highest rating in CS?",                         "ranking/top"),
    ("who is the easiest marker in CS?",                          "ranking/difficulty"),
    ("who has the most reviews in math?",                         "ranking/count"),

    # Negative ranking
    ("who should I avoid in engineering?",                        "ranking/bottom"),
    ("who has the worst reviews in computer science?",            "ranking/bottom"),

    # Comparison
    ("who is better, Kahl or Sekerinski?",                       "comparison"),

    # Off-topic
    ("how do I make cookies?",                                    "off-topic/unrelated"),
    ("who is the best prof at Waterloo?",                         "off-topic/wrong-school"),
]

for q, category in QUESTIONS:
    r = requests.post(BASE, json={"query": q})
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
