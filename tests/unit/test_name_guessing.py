import pandas as pd

from api.logic import equivalent_first_names, fuzzy_surname, resolve_named_prof

GROUPS = [{"vincent", "vince"}, {"christopher", "chris"}, {"michael", "mike"}]

PROFS = pd.DataFrame([
    {"first_name": "Vincent", "last_name": "Leung", "department": "Engineering",
     "rmp_avg_rating": 5.0, "rmp_num_ratings": 29},
    {"first_name": "Chris", "last_name": "McLean", "department": "Mathematics",
     "rmp_avg_rating": 4.0, "rmp_num_ratings": 20},
    {"first_name": "Daniel", "last_name": "McLean", "department": "Biology",
     "rmp_avg_rating": 3.0, "rmp_num_ratings": 10},
    {"first_name": "Anna", "last_name": "Smith", "department": "Math",
     "rmp_avg_rating": 3.0, "rmp_num_ratings": 8},
    {"first_name": "Ben", "last_name": "Smith", "department": "Physics",
     "rmp_avg_rating": 4.5, "rmp_num_ratings": 20},
    {"first_name": "Wolfram", "last_name": "Kahl", "department": "Computer Science",
     "rmp_avg_rating": 1.9, "rmp_num_ratings": 155},
])


def _resolve(first, last):
    return resolve_named_prof(first, last, PROFS, GROUPS, max_options=5)


# --- equivalent_first_names / fuzzy_surname ---

def test_nickname_group_expands():
    assert equivalent_first_names("vince", GROUPS) == {"vince", "vincent"}


def test_unknown_first_name_is_itself():
    assert equivalent_first_names("zelda", GROUPS) == {"zelda"}


def test_fuzzy_corrects_close_surname():
    assert fuzzy_surname("maclean", {"mclean", "smith", "kahl"}) == "mclean"


def test_fuzzy_returns_none_for_exact_or_far():
    assert fuzzy_surname("smith", {"smith", "mclean"}) is None      # exact, not a correction
    assert fuzzy_surname("zzzzzz", {"smith", "mclean"}) is None     # nothing close


# --- resolve_named_prof ---

def test_nickname_first_name_only():
    r = _resolve("Vince", None)
    assert r["kind"] == "single"
    assert r["row"]["last_name"] == "Leung"
    assert r["note"] == "Vincent Leung"          # signals the nickname guess


def test_nickname_full_name():
    r = _resolve("Vince", "Leung")
    assert r["kind"] == "single" and r["row"]["first_name"] == "Vincent"
    assert r["note"] == "Vincent Leung"


def test_misspelled_surname_with_first_name_narrows():
    r = _resolve("Chris", "maclean")             # data has "Chris McLean"
    assert r["kind"] == "single"
    assert (r["row"]["first_name"], r["row"]["last_name"]) == ("Chris", "McLean")
    assert r["note"] == "Chris McLean"           # signals the spelling correction


def test_exact_full_name_no_note():
    r = _resolve("Anna", "Smith")
    assert r["kind"] == "single" and r["note"] is None


def test_first_name_in_last_slot_resolves():
    # classifier tagged the first name "Wolfram" as a last name
    r = _resolve(None, "Wolfram")
    assert r["kind"] == "single" and r["row"]["last_name"] == "Kahl"
    assert r["note"] is None                     # exact first-name match, not a guess


def test_ambiguous_surname_disambiguates():
    r = _resolve(None, "Smith")
    assert r["kind"] == "disambig"
    assert len(r["response"]["disambig_options"]) == 2


def test_unknown_name_returns_none():
    assert _resolve("Nobody", "Atall")["kind"] == "none"
