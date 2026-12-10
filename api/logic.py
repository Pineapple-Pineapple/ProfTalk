"""Pure, dependency-free logic extracted from api/query.py.

No imports of langchain / anthropic / sentence-transformers so this module can be
imported and unit-tested without loading models or an API key.
"""
import difflib
import re

import pandas as pd


# McMaster codes are <digit><letter><alnum>(<alnum>)<digit>, e.g. 2C03, 1A03, 2LC3, 1ZA3.
# Requiring a letter in position 2 avoids matching bare years like "2024".
_RAW_CODE_RE = re.compile(r'\b([A-Za-z]{2,9}\s+)?(\d[A-Za-z][A-Za-z0-9]{1,2}\d)\b')


def _known_prefixes(course_codes: set[str]) -> set[str]:
    return {c.split(" ", 1)[0] for c in course_codes if " " in c}


def _captured_prefix(group: str | None, course_codes: set[str]) -> str:
    """Uppercase the captured prefix token only if it's a real course-code prefix.
    Case-insensitive on purpose (most users type "compsci", not "COMPSCI") but still
    rejects stray words ("is", "hardest") that happen to be letters, since those never
    match a real prefix."""
    token = (group or "").strip().upper()
    return token if token in _known_prefixes(course_codes) else ""


def raw_course_code(query: str, course_codes: set[str]) -> str:
    """Pull a course-code token straight from the user's text (e.g. '2lc3', 'COMPSCI 2DM3',
    'compsci 2dm3'). The intent model sometimes mangles bare codes (e.g. '1za3' ->
    'LIFESCI 1Z03'); the literal input is authoritative.

    A prefix is kept (case-insensitively) only when it's a real course-code prefix, so a
    department typed lowercase isn't lost but stray words aren't grabbed either — this
    matters because a bare suffix can be ambiguous across departments (e.g. 4ML3 exists
    under COMPSCI, MATLS, and ENGLISH).

    Returns "" only when no code-shaped token is present at all. A code-shaped token that
    matches no real course is still returned as-is (tagged "unresolved" by virtue of
    `expand_partial_code` on it coming back empty) rather than nulled out — callers can
    then give an honest "no data for X" answer instead of silently losing the fact that a
    course was named."""
    m = _RAW_CODE_RE.search(query)
    if not m:
        return ""
    prefix = _captured_prefix(m.group(1), course_codes)
    return f"{prefix} {m.group(2).upper()}".strip()


def raw_course_codes(query: str, course_codes: set[str]) -> list[str]:
    """Every course-code token in the text that resolves to a real course, canonicalized
    and de-duplicated in order. Used to detect course-vs-course comparison queries — unlike
    `raw_course_code`, unresolved tokens are dropped here since a comparison needs real
    courses on both sides."""
    seen: set[str] = set()
    out: list[str] = []
    for m in _RAW_CODE_RE.finditer(query):
        prefix = _captured_prefix(m.group(1), course_codes)
        raw = f"{prefix} {m.group(2).upper()}".strip()
        expanded = expand_partial_code(raw, course_codes)
        if expanded and expanded[0] not in seen:
            seen.add(expanded[0])
            out.append(expanded[0])
    return out


def alias_prefixes(course_prefix: str, department: str, query: str, alias_map: dict) -> set[str]:
    """Resolve a program abbreviation to the real course-code prefixes it covers.
    `alias_map` has lower-cased keys mapping to lists of uppercase prefixes (from
    settings). An alias token is matched FIRST in the raw query (most reliable, since
    the intent model may rephrase 'ibio' as e.g. 'integrative biology'), then against
    the model's course_prefix/department. Falls back to the literal course_prefix
    (preserving single-prefix behavior), else the empty set."""
    text = (query or "").lower()
    for key in alias_map:
        if re.search(r"\b" + re.escape(key) + r"\b", text):
            return set(alias_map[key])
    for key in (course_prefix.lower(), (department or "").lower()):
        if key and key in alias_map:
            return set(alias_map[key])
    return {course_prefix} if course_prefix else set()


def expand_partial_code(code: str, course_codes: set[str]) -> list[str]:
    if code in course_codes:
        return [code]
    normalized = code.upper().replace(" ", "")
    matches = [c for c in course_codes
               if c.replace(" ", "") == normalized or c.replace(" ", "").endswith(normalized)]
    if not matches:
        m = re.search(r'(\d\w+)$', normalized)
        if m:
            suffix = m.group(1)
            matches = [c for c in course_codes if c.replace(" ", "").endswith(suffix)]
    return matches


def disambig_response(last_name: str, matches: pd.DataFrame, max_options: int) -> dict:
    options = [
        {
            "name": f"{r['first_name']} {r['last_name']}",
            "department": r.get("department") or "",
            "rmp_rating": round(float(r["rmp_avg_rating"]), 1),
            "rmp_num_ratings": int(r["rmp_num_ratings"]),
        }
        for _, r in matches.head(max_options).iterrows()
    ]
    return {
        "kind": "disambig",
        "answer": f"Found {len(matches)} professors named "
                  f"{last_name.capitalize()} — which did you mean?",
        "disambig_options": options,
    }


def merge_duplicate_profs(df: pd.DataFrame) -> pd.DataFrame:
    """Merge rows where two RMP profiles share the same full name (cross-dept duplicates).
    Keeps the dominant profile's prof_id/department; combines num_ratings and
    weighted-averages all score columns."""
    _WEIGHTED = ["rmp_avg_rating", "rmp_avg_difficulty", "rmp_pct_would_take_again",
                 "avg_clarity", "avg_helpfulness"]
    df = df.copy()
    df["_full"] = df["first_name"] + " " + df["last_name"]
    singles = df[~df.duplicated("_full", keep=False)].drop(columns=["_full"])
    dupes = df[df.duplicated("_full", keep=False)]
    merged = []
    for _, group in dupes.groupby("_full"):
        dom = group.loc[group["rmp_num_ratings"].idxmax()].copy()
        total = group["rmp_num_ratings"].sum()
        dom["rmp_num_ratings"] = total
        if total > 0:
            for col in _WEIGHTED:
                if col in group.columns:
                    dom[col] = (group[col] * group["rmp_num_ratings"]).sum() / total
        merged.append(dom)
    if not merged:
        return singles
    return pd.concat([singles, pd.DataFrame(merged)], ignore_index=True).drop(
        columns=["_full"], errors="ignore")


def build_dept_prefix_map(reviews_df: pd.DataFrame, professors: pd.DataFrame,
                          threshold: float) -> dict[str, set[str]]:
    """dept (lowercase) -> set of course-code prefixes owned by that dept (> threshold of reviews).
    reviews_df must already have a '_prefix' column."""
    merged = reviews_df.merge(professors[["prof_id", "department"]], on="prof_id", how="inner")
    merged["_dept_lower"] = merged["department"].str.lower()
    total_by_prefix = merged.groupby("_prefix").size()
    dept_prefix = merged.groupby(["_dept_lower", "_prefix"]).size()
    result: dict[str, set[str]] = {}
    for (dept, prefix), count in dept_prefix.items():
        if count / total_by_prefix[prefix] > threshold:
            result.setdefault(dept, set()).add(prefix)
    return result


def regret(s: pd.Series, min_retake: int) -> float:
    """Fraction who would NOT take again; neutral 0.5 below the sample floor."""
    valid = s.dropna()
    if len(valid) < min_retake:
        return 0.5
    return float((valid == 0).sum() / len(valid))


def norm(col: pd.Series) -> pd.Series:
    """Min-max normalise a column to 0-1 (robust to a zero-width range)."""
    mn, mx = col.min(), col.max()
    return (col - mn) / (mx - mn + 1e-9)


def course_score(stats: pd.DataFrame, difficulty_w: float, clarity_w: float,
                 regret_w: float) -> pd.Series:
    """Combined 0-1 'hardness' score over a candidate set of course stats."""
    return (
        norm(stats["avg_difficulty"]) * difficulty_w
        + (1 - norm(stats["avg_clarity"])) * clarity_w
        + norm(stats["pct_no_retake"]) * regret_w
    )


def resolve_prof_name(name: str, professors: pd.DataFrame,
                      prof_by_full_name: dict, reviews_df: pd.DataFrame,
                      max_options: int, course_code: str = None) -> "pd.Series | dict":
    """Returns a professor row (pd.Series) or a disambig/error dict.
    course_code is used to break ties when a name is ambiguous."""
    name = name.strip()
    if name.lower() in prof_by_full_name:
        return prof_by_full_name[name.lower()]
    parts = name.split()
    last = parts[-1].lower()
    first = parts[0].lower()
    last_matches = professors[professors["last_name"].str.lower() == last]
    first_matches = professors[professors["first_name"].str.lower() == first]

    def _narrow_by_course(matches: pd.DataFrame) -> pd.DataFrame:
        if not course_code or matches.empty:
            return matches
        taught = set(reviews_df[reviews_df["course_code"] == course_code]["prof_id"].astype(str))
        narrowed = matches[matches["prof_id"].astype(str).isin(taught)]
        if not narrowed.empty:
            return narrowed
        prefix = course_code.split()[0] if " " in course_code else ""
        if prefix:
            prefix_taught = set(reviews_df[reviews_df["_prefix"] == prefix]["prof_id"].astype(str))
            narrowed_prefix = matches[matches["prof_id"].astype(str).isin(prefix_taught)]
            if not narrowed_prefix.empty:
                return narrowed_prefix
        return matches

    if len(last_matches) == 1:
        return last_matches.iloc[0]
    if len(first_matches) == 1:
        return first_matches.iloc[0]
    for candidates in (last_matches, first_matches):
        if len(candidates) > 1:
            narrowed = _narrow_by_course(candidates)
            if len(narrowed) == 1:
                return narrowed.iloc[0]
    if len(last_matches) > 1:
        return disambig_response(last, last_matches, max_options)
    if len(first_matches) > 1:
        return disambig_response(first, first_matches, max_options)
    return {"kind": "error", "answer": f"No professor found matching '{name}'.", "professors": []}


def equivalent_first_names(token: str, groups: list[set[str]]) -> set[str]:
    """All interchangeable forms of a first name (lower-cased), including the token.
    Returns {token} when no nickname group contains it."""
    t = (token or "").strip().lower()
    if not t:
        return set()
    for group in groups:
        if t in group:
            return {g.lower() for g in group} | {t}
    return {t}


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fuzzy_surname(token: str, surnames: set[str]) -> str | None:
    """Conservative surname typo-correction. Assumes `token` is NOT an exact surname.
    Returns the closest real surname only when it is within edit distance 2 AND is a
    single clear winner; otherwise None (so we never silently guess the wrong person)."""
    t = (token or "").strip().lower()
    if not t or t in surnames:
        return None
    close = [c for c in difflib.get_close_matches(t, surnames, n=3, cutoff=0.8)
             if _edit_distance(t, c) <= 2]
    if not close:
        return None
    if len(close) == 1:
        return close[0]
    # multiple near matches -> only accept if there is a strict best
    return close[0] if _edit_distance(t, close[0]) < _edit_distance(t, close[1]) else None


def resolve_named_prof(first, last, professors, nickname_groups, max_options) -> dict:
    """Resolve an intended professor from (first, last) name tokens, tolerating
    nicknames and misspelled surnames. The classifier sometimes swaps the slots, so
    both assignments are tried for a full name. Returns one of:
      {"kind":"single","row":<Series>,"note":<full name or None>}
      {"kind":"disambig","response":<dict>}
      {"kind":"none"}
    `note` is the canonical "First Last" when a nickname/spelling guess was made (so the
    caller can have the answer clarify who it means), else None."""
    first = (first or "").strip().lower()
    last = (last or "").strip().lower()
    tokens = [t for t in (last, first) if t]
    if not tokens:
        return {"kind": "none"}

    fn = professors["first_name"].astype(str).str.lower()
    ln = professors["last_name"].astype(str).str.lower()
    surnames = set(ln.dropna())

    def _single(row, fcand, corrected):
        rf, rl = str(row["first_name"]), str(row["last_name"])
        guessed = (bool(fcand) and rf.lower() != fcand) or bool(corrected)
        return {"kind": "single", "row": row, "note": (f"{rf} {rl}" if guessed else None)}

    # Two distinct tokens: a full name. Try both slot assignments.
    if len(tokens) == 2:
        disambig = None
        for fcand, lcand in ((first, last), (last, first)):
            group = equivalent_first_names(fcand, nickname_groups)
            if lcand in surnames:
                lset, corrected = {lcand}, None
            else:
                corr = fuzzy_surname(lcand, surnames)
                lset, corrected = ({corr}, corr) if corr else (set(), None)
            if not lset:
                continue
            df = professors[fn.isin(group) & ln.isin(lset)]
            if len(df) == 1:
                return _single(df.iloc[0], fcand, corrected)
            if len(df) > 1 and disambig is None:
                disambig = disambig_response(corrected or lcand, df, max_options)
        if disambig is not None:
            return {"kind": "disambig", "response": disambig}

    # One token (or the full-name attempt found nothing): exact surname, then first
    # name (with nicknames), then a corrected surname as a last resort.
    for tok in tokens:
        df = professors[ln == tok]
        if len(df) == 1:
            return _single(df.iloc[0], "", None)
        if len(df) > 1:
            return {"kind": "disambig", "response": disambig_response(tok, df, max_options)}

        df = professors[fn.isin(equivalent_first_names(tok, nickname_groups))]
        if len(df) == 1:
            return _single(df.iloc[0], tok, None)
        if len(df) > 1:
            return {"kind": "disambig", "response": disambig_response(tok, df, max_options)}

        corr = fuzzy_surname(tok, surnames)
        if corr:
            df = professors[ln == corr]
            if len(df) == 1:
                return _single(df.iloc[0], "", corr)
            if len(df) > 1:
                return {"kind": "disambig", "response": disambig_response(corr, df, max_options)}

    return {"kind": "none"}
