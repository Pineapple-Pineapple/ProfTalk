import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import urllib3
from bs4 import BeautifulSoup
from tqdm import tqdm

from pipeline.common import atomic_write_json

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CALENDAR_BASE = "https://academiccalendars.romcmaster.ca"
CALENDAR_URL = f"{CALENDAR_BASE}/content.php"
CALENDAR_PARAMS = {
    "catoid": "65",
    "navoid": "14802",
    "filter[item_type]": "3",
    "filter[only_active]": "1",
    "filter[3]": "1",
}
TOTAL_PAGES = 34

_COURSE_RE = re.compile(r"^([A-Z][A-Z0-9]+)\s+(\d[A-Z0-9]{2,4})")
_CODE_RE = re.compile(r"\d[A-Z0-9]{2,4}")
_DEAD_CODE_RE = re.compile(r"\b([A-Z]{2,10})\s+(\d[A-Z0-9]{2,4})\b")


def _get(url, params=None):
    return requests.get(url, params=params, timeout=10, verify=False)


def scrape_canonical_courses(raw_dir: Path) -> tuple[list[str], dict[str, dict]]:
    """
    Scrape all TOTAL_PAGES calendar pages.
    Returns (sorted_codes, {code: {"url": ..., "title": ...}}).
    """
    courses: dict[str, dict] = {}

    for page in tqdm(range(1, TOTAL_PAGES + 1), desc="Scraping calendar", unit="page"):
        resp = _get(CALENDAR_URL, {**CALENDAR_PARAMS, "filter[cpage]": page})
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        for link in soup.find_all("a", href=re.compile(r"preview_course_nopop")):
            text = link.get_text(strip=True)
            m = _COURSE_RE.match(text)
            if m:
                code = f"{m.group(1)} {m.group(2)}"
                title = re.sub(r"^[A-Z0-9]+\s+\d[A-Z0-9]{2,4}\s*[-–]\s*", "", text).strip() or None
                href = str(link["href"]).lstrip("/")
                courses[code] = {"url": f"{CALENDAR_BASE}/{href}", "title": title}

        time.sleep(0.2)

    return sorted(courses), courses


def _empty(code: str, title: str | None) -> dict:
    return {
        "course_code": code, "title": title, "units": None, "description": None,
        "prerequisites": [], "prerequisites_dead": [],
        "antirequisites": [], "antirequisites_dead": [],
    }


def _parse_course_page(code: str, title: str | None, html: str, canonical_set: set) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    main_p = next(
        (p for p in soup.find_all("p")
         if code in p.get_text() and "unit" in p.get_text().lower()),
        None,
    )
    if main_p is None:
        return _empty(code, title)

    full_text = main_p.get_text(" ", strip=True)

    um = re.search(r"(\d+(?:\.\d+)?)\s+unit", full_text, re.I)
    units = float(um.group(1)) if um else None

    prereq_m = re.search(r"Prerequisite\(s\)\s*:?", full_text, re.I)
    antireq_m = re.search(r"Antirequisite\(s\)\s*:?", full_text, re.I)

    desc_start = um.end() if um else 0
    desc_end = min(
        prereq_m.start() if prereq_m else len(full_text),
        antireq_m.start() if antireq_m else len(full_text),
    )
    description = full_text[desc_start:desc_end].strip() or None

    linked_with_pos: list[tuple[str, int]] = []
    for a in main_p.find_all("a", href=re.compile(r"preview_course_nopop")):
        a_text = a.get_text(strip=True)
        m = _COURSE_RE.match(a_text)
        if m:
            linked_code = f"{m.group(1)} {m.group(2)}"
            pos = full_text.find(a_text)
            if pos >= 0:
                linked_with_pos.append((linked_code, pos))

    def linked_in(start: int, end: int) -> list[str]:
        return list(dict.fromkeys(c for c, pos in linked_with_pos if start <= pos < end))

    parent_prefix = code.split()[0] if " " in code else ""

    def dead_in(text_slice: str, linked: list[str]) -> list[str]:
        found = []
        for m in _DEAD_CODE_RE.finditer(text_slice):
            candidate = f"{m.group(1)} {m.group(2)}"
            if candidate not in linked and candidate not in canonical_set:
                found.append(candidate)
        # Bare codes like "2MJ3" with no department prefix — expand using parent course prefix
        if parent_prefix:
            for m in re.finditer(r"\b(\d[A-Z0-9]{2,4})\b", text_slice):
                candidate = f"{parent_prefix} {m.group(1)}"
                if candidate not in linked and candidate not in canonical_set and candidate not in found:
                    found.append(candidate)
        return list(dict.fromkeys(found))

    prereqs_linked, prereqs_dead = [], []
    if prereq_m:
        ps = prereq_m.end()
        pe = antireq_m.start() if antireq_m and antireq_m.start() > ps else len(full_text)
        prereqs_linked = linked_in(ps, pe)
        prereqs_dead = dead_in(full_text[ps:pe], prereqs_linked)

    antireqs_linked, antireqs_dead = [], []
    if antireq_m:
        as_ = antireq_m.end()
        antireqs_linked = linked_in(as_, len(full_text))
        antireqs_dead = dead_in(full_text[as_:], antireqs_linked)

    return {
        "course_code": code,
        "title": title,
        "units": units,
        "description": description,
        "prerequisites": prereqs_linked,
        "prerequisites_dead": prereqs_dead,
        "antirequisites": antireqs_linked,
        "antirequisites_dead": antireqs_dead,
    }


def _fetch_one(code: str, meta: dict, canonical_set: set) -> dict:
    try:
        resp = _get(meta["url"])
        resp.raise_for_status()
        return _parse_course_page(code, meta.get("title"), resp.text, canonical_set)
    except Exception as e:
        return {**_empty(code, meta.get("title")), "fetch_error": str(e)}


def fetch_course_details(
    course_meta: dict[str, dict],
    canonical_set: set,
    raw_dir: Path,
    max_workers: int = 10,
) -> dict:
    details: dict[str, dict] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_fetch_one, code, meta, canonical_set): code
            for code, meta in course_meta.items()
        }
        with tqdm(as_completed(futures), total=len(futures), desc="Fetching course details", unit="course") as pbar:
            for future in pbar:
                code = futures[future]
                result = future.result()
                details[code] = result
                if result.get("fetch_error"):
                    tqdm.write(f"Warning: {code}: {result['fetch_error']}")

    out = raw_dir / "courses.json"
    atomic_write_json(out, details)
    print(f"Saved details for {len(details)} courses -> {out}")
    return details


def build_index(courses: list[str], dead_courses: list[str] | None = None) -> dict:
    exact: dict[str, str] = {}
    by_code: dict[str, list[str]] = {}
    for c in list(courses) + list(dead_courses or []):
        parts = c.split(" ", 1)
        if len(parts) != 2:
            continue
        prefix, code = parts
        exact[f"{prefix}{code}"] = c
        by_code.setdefault(code, []).append(c)
    return {"exact": exact, "by_code": by_code}


def _explicit_prefix(raw: str) -> str | None:
    m = re.match(r"^([A-Z]{2,10})\s*\d", raw.upper())
    return m.group(1) if m else None


def _resolve_one(raw: str, index: dict) -> str | None:
    if not raw or not raw.strip():
        return None
    key = re.sub(r"\s+", "", raw.upper())
    if key in index["exact"]:
        return index["exact"][key]
    m = _CODE_RE.search(raw.upper())
    if not m:
        return None
    candidates = index["by_code"].get(m.group(), [])
    if not candidates:
        return None
    explicit = _explicit_prefix(raw)
    if explicit:
        candidates = [
            c for c in candidates
            if c.split()[0].startswith(explicit) or explicit.startswith(c.split()[0])
        ]
    return candidates[0] if len(candidates) == 1 else None


def stable_review_ids(prof_id: str, prof_reviews: list[dict]) -> list[str]:
    """Deterministic review ids (same review -> same id on every run), unlike random uuids.
    Identical duplicate reviews get a #n suffix so ids stay unique."""
    seen: dict[str, int] = {}
    out = []
    for r in prof_reviews:
        key = "|".join(str(r.get(k) or "") for k in ("date", "class", "comment"))
        h = hashlib.sha1(f"{prof_id}|{key}".encode()).hexdigest()[:16]
        n = seen.get(h, 0)
        seen[h] = n + 1
        out.append(h if n == 0 else f"{h}#{n}")
    return out


def normalize_all_reviews(reviews: dict, index: dict, artifacts_dir: Path) -> dict:
    normalized: dict[str, list] = {}

    for prof_id, prof_reviews in tqdm(reviews.items(), desc="Normalizing reviews", unit="prof"):
        raw_courses = list({r["class"] for r in prof_reviews if r.get("class")})

        resolved: dict[str, str] = {}
        ambiguous: list[str] = []
        for raw in raw_courses:
            result = _resolve_one(raw, index)
            if result:
                resolved[raw] = result
            else:
                ambiguous.append(raw)

        if ambiguous and resolved:
            prefix_freq: dict[str, int] = {}
            for canonical in resolved.values():
                p = canonical.split()[0]
                prefix_freq[p] = prefix_freq.get(p, 0) + 1
            for raw in ambiguous:
                m = _CODE_RE.search(raw.upper())
                if not m:
                    continue
                candidates = index["by_code"].get(m.group(), [])
                if not candidates:
                    continue
                best = max(candidates, key=lambda c: prefix_freq.get(c.split()[0], 0))
                if prefix_freq.get(best.split()[0], 0) > 0:
                    resolved[raw] = best

        ids = stable_review_ids(prof_id, prof_reviews)
        normalized[prof_id] = [
            {"review_id": rid, "course_code": resolved.get(r.get("class")), **r}
            for rid, r in zip(ids, prof_reviews)
        ]

    out = artifacts_dir / "reviews_enriched.json"
    atomic_write_json(out, normalized)
    total = sum(len(v) for v in normalized.values())
    print(f"Saved {total} enriched reviews -> {out}")
    return normalized


def load_courses(raw_dir, refresh: bool = False) -> dict:
    """Course catalog index (scraped once and cached in raw/courses.json)."""
    details_path = raw_dir / "courses.json"
    if details_path.exists() and not refresh:
        details = json.loads(details_path.read_text())
        courses = sorted(details.keys())
        print(f"Using cached course details ({len(courses)} courses)")
    else:
        courses, course_meta = scrape_canonical_courses(raw_dir)
        details = fetch_course_details(course_meta, set(courses), raw_dir)

    dead_courses: list[str] = sorted({
        code
        for d in details.values()
        for field in ("prerequisites_dead", "antirequisites_dead")
        for code in d.get(field, [])
    })
    print(f"Found {len(dead_courses)} dead course codes for index")
    return build_index(courses, dead_courses)
