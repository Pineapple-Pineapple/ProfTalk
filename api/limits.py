"""Question limits and a monthly budget, so a public demo can't run up the model bill.

DailyLimits: questions per day, reset at midnight Toronto time. Running out of good answers means cheaper ones, not
a refusal; only the second number in each pair refuses.
  browser  On ProfTalk, `good` questions get the good model and the rest, up to `per_day`, the cheap one. Tracked
           with a random ID in a cookie, not by IP address, because everyone on campus Wi-Fi shares a few of those.
  site     The ask box on samueld.ca: `site_per_day` questions, always the cheap model, counted separately.
  address  `address_good` good answers and `address_per_day` questions per IP address (IPv6: per /64), which stops
           someone clearing cookies forever.
Counts live in memory: no addresses are written to disk, and a restart clears them.

MonthlyBudget: what the answers really cost, from the token usage of each one. The good model is available until
`good_until` dollars and the cheap one until `stop_at`; then nothing is until next month. The total is kept in a
file so restarts don't reset it.

Both rely on the API running as a single process, as it does in the Dockerfile.
"""

from __future__ import annotations

import datetime
import ipaddress
import json
import logging
import pathlib
import threading
from collections import Counter
from dataclasses import dataclass
from typing import Callable
from zoneinfo import ZoneInfo

log = logging.getLogger("proftalk.limits")
TORONTO = ZoneInfo("America/Toronto")

# $ per million tokens: input, output, cache read, 5-minute cache write (Haiku: prompts up to 100K tokens)
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}


def cost(model: str, usage: dict) -> float:
    """Dollars for one answer. An unlisted model is priced like the dearest one, so the cap still holds."""
    prices = PRICES.get(model) or max(PRICES.values())
    kinds = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return sum(usage.get(k, 0) * p for k, p in zip(kinds, prices)) / 1e6


class LimitReached(Exception):
    def __init__(self, scope: str, limit: int = 0):
        super().__init__(scope)
        self.scope, self.limit = scope, limit


def message(e: LimitReached) -> str:
    return {
        "app": f"You've used your {e.limit} questions for today. You get {e.limit} more after midnight.",
        "site": "You've used today's question here. You can keep asking on ProfTalk.",
        "address": "Your network has reached today's question limit. Try again after midnight, or from another network.",
        "budget": "ProfTalk has used up its budget for this month. It'll be back on the 1st.",
    }[e.scope]


def address_key(ip: str) -> str:
    """One key per IPv4 address or IPv6 /64, since a single home or phone gets a whole /64."""
    try:
        addr = ipaddress.ip_address(ip.strip())
    except ValueError:
        return "unknown"
    if addr.version == 6:
        return str(ipaddress.ip_network((addr, 64), strict=False))
    return str(addr)


@dataclass
class Ticket:
    good: bool                      # may use the good model
    left: int                       # questions left today from this source
    give_back: Callable[[], None]   # un-count it, if answering failed


class DailyLimits:
    def __init__(self, good: int = 5, per_day: int = 10, site_per_day: int = 1, address_good: int = 30,
                 address_per_day: int = 100, today=None):
        self.good, self.per_day = good, {"app": per_day, "site": site_per_day}
        self.address_good, self.address_per_day = address_good, address_per_day
        self._today = today or (lambda: datetime.datetime.now(TORONTO).date())
        self._day = None
        self._used: Counter = Counter()
        self._lock = threading.Lock()

    def take(self, visitor: str, address: str, source: str = "app", good_available: bool = True) -> Ticket:
        browser, network = (source, visitor), ("address", address_key(address))
        with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._used = day, Counter()
            used = self._used
            for key, limit in ((browser, self.per_day[source]), (network, self.address_per_day)):
                if used[key] >= limit:
                    raise LimitReached(key[0], limit)
            good = (good_available and source == "app" and used[("good", browser)] < self.good
                    and used[("good", network)] < self.address_good)
            counted = [browser, network] + ([("good", browser), ("good", network)] if good else [])
            used.update(counted)
            left = self.per_day[source] - used[browser]

        def give_back():
            with self._lock:
                if self._day == day:
                    self._used.subtract(counted)

        return Ticket(good, left, give_back)


class MonthlyBudget:
    def __init__(self, path, good_until: float = 8.0, stop_at: float = 10.0, month=None):
        self.path, self.good_until, self.stop_at = pathlib.Path(path), good_until, stop_at
        self._month = month or (lambda: datetime.datetime.now(TORONTO).strftime("%Y-%m"))
        self._lock = threading.Lock()
        try:
            saved = json.loads(self.path.read_text())
            self._current, self._dollars = saved["month"], float(saved["dollars"])
        except FileNotFoundError:
            self._current, self._dollars = self._month(), 0.0

    def spent(self) -> float:
        with self._lock:
            return self._dollars if self._month() == self._current else 0.0

    def spend(self, dollars: float):
        with self._lock:
            if self._month() != self._current:
                self._current, self._dollars = self._month(), 0.0
            self._dollars += dollars
            try:
                tmp = self.path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"month": self._current, "dollars": round(self._dollars, 6)}))
                tmp.replace(self.path)
            except OSError:  # still counted in memory; an answer that's already paid for shouldn't fail
                log.exception("could not save the monthly spend to %s", self.path)
            log.info("cost $%.4f, $%.2f so far in %s", dollars, self._dollars, self._current)
