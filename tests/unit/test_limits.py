import datetime

import pytest

from api.limits import DailyLimits, LimitReached, MonthlyBudget, address_key, cost, message


def make(**kw):
    clock = {"day": datetime.date(2026, 12, 18)}
    return DailyLimits(today=lambda: clock["day"], **kw), clock


def stopped(limits, *args):
    with pytest.raises(LimitReached) as e:
        limits.take(*args)
    return e.value


def test_five_good_then_five_cheap_then_stopped():
    limits, _ = make()
    tickets = [limits.take("a", "1.1.1.1") for _ in range(10)]
    assert [t.good for t in tickets] == [True] * 5 + [False] * 5
    assert [t.left for t in tickets] == list(range(9, -1, -1))
    e = stopped(limits, "a", "1.1.1.1")
    assert e.scope == "app" and "10 questions" in message(e)


def test_people_sharing_an_address_have_separate_limits():
    limits, _ = make()
    for _ in range(10):
        limits.take("a", "1.1.1.1")
    t = limits.take("b", "1.1.1.1")
    assert t.good and t.left == 9


def test_clearing_cookies_gets_cheap_answers_then_none():
    limits, _ = make(address_good=2, address_per_day=3)
    assert [limits.take(f"new-{i}", "1.1.1.1").good for i in range(3)] == [True, True, False]
    assert stopped(limits, "new-3", "1.1.1.1").scope == "address"
    assert limits.take("new-3", "2.2.2.2").good


def test_site_gets_one_cheap_answer_and_leaves_the_ten():
    limits, _ = make()
    t = limits.take("a", "1.1.1.1", "site")
    assert not t.good and t.left == 0
    assert stopped(limits, "a", "1.1.1.1", "site").scope == "site"
    t = limits.take("a", "1.1.1.1")
    assert t.good and t.left == 9


def test_cheap_answers_dont_use_up_good_ones():
    limits, _ = make()
    assert not limits.take("a", "1.1.1.1", "app", False).good
    assert sum(limits.take("a", "1.1.1.1").good for _ in range(9)) == 5


def test_refused_questions_are_not_counted():
    limits, _ = make(per_day=1, address_per_day=2)
    limits.take("a", "1.1.1.1")
    for _ in range(5):
        stopped(limits, "a", "1.1.1.1")
    limits.take("b", "1.1.1.1")


def test_failed_question_is_given_back():
    limits, _ = make(good=1, per_day=1)
    limits.take("a", "1.1.1.1").give_back()
    t = limits.take("a", "1.1.1.1")
    assert t.good and t.left == 0


def test_resets_at_midnight():
    limits, clock = make(per_day=1)
    old = limits.take("a", "1.1.1.1")
    clock["day"] += datetime.timedelta(days=1)
    assert limits.take("a", "1.1.1.1").left == 0
    old.give_back()  # yesterday's question must not free up one today
    stopped(limits, "a", "1.1.1.1")


def test_ipv6_is_limited_per_64():
    assert address_key("2001:db8:1:2::1") == address_key("2001:db8:1:2:ffff::9")
    assert address_key("2001:db8:1:2::1") != address_key("2001:db8:1:3::1")
    assert address_key("junk") == "unknown"


def test_budget_survives_a_restart_and_resets_each_month(tmp_path):
    now = {"month": "2026-12"}
    open_budget = lambda: MonthlyBudget(tmp_path / "spend.json", month=lambda: now["month"])  # noqa: E731
    budget = open_budget()
    budget.spend(6)
    budget.spend(3)
    assert open_budget().spent() == 9
    now["month"] = "2027-01"
    assert budget.spent() == 0 and open_budget().spent() == 0
    budget.spend(1)
    assert open_budget().spent() == 1


def test_cost_of_one_answer():
    usage = {"input_tokens": 4396, "output_tokens": 1993, "cache_read_input_tokens": 4478,
             "cache_creation_input_tokens": 2239, "requests": 3}
    assert cost("claude-sonnet-5-5", usage) == pytest.approx(0.03477, abs=1e-5)
    assert cost("claude-haiku-5-5", usage) == pytest.approx(0.00176, abs=1e-5)
    assert cost("some-new-model", usage) == cost("claude-opus-5-5", usage)
