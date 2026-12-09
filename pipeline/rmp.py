"""RateMyProfessors GraphQL client: one place for HTTP, retries, rate limiting and pagination."""

from __future__ import annotations

import time
from typing import Callable, Iterator

import requests

RMP_URL = "https://www.ratemyprofessors.com/graphql"
HEADERS = {
    "Content-Type": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 6.1; WOW64; rv:40.0) Gecko/20100101 Firefox/40.0",
}
RETRY_STATUS = {429, 500, 502, 503, 504}


class RMPError(RuntimeError):
    """The request kept failing after all retries."""


class RMPGraphQLError(RuntimeError):
    """RMP answered, but with GraphQL errors (retrying won't help)."""


class RMPClient:
    def __init__(self, delay: float = 0.2, retries: int = 5, timeout: float = 30.0, backoff: float = 2.0,
                 session: requests.Session | None = None, sleep: Callable[[float], None] = time.sleep):
        self.delay, self.retries, self.timeout, self.backoff = delay, retries, timeout, backoff
        self.session = session or requests.Session()
        self.sleep = sleep
        self.requests_made = 0
        self._last = 0.0

    def _throttle(self):
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            self.sleep(wait)
        self._last = time.monotonic()

    def post(self, query: str, variables: dict) -> dict:
        """POST a GraphQL query and return its `data`. Retries network errors, 429 and 5xx with
        exponential backoff (honoring Retry-After); raises RMPGraphQLError on GraphQL errors."""
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            self._throttle()
            self.requests_made += 1
            try:
                resp = self.session.post(RMP_URL, json={"query": query, "variables": variables},
                                         headers=HEADERS, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
            else:
                if resp.status_code in RETRY_STATUS:
                    last_err = RMPError(f"HTTP {resp.status_code}")
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit() and attempt < self.retries:
                        self.sleep(min(float(retry_after), 300))
                        continue
                else:
                    resp.raise_for_status()
                    body = resp.json()
                    if errors := body.get("errors"):
                        raise RMPGraphQLError(errors[0].get("message", str(errors)))
                    return body["data"]
            if attempt < self.retries:
                self.sleep(min(self.backoff ** attempt, 60))
        raise RMPError(f"request failed after {self.retries + 1} attempts: {last_err}")

    def paginate(self, query: str, variables: dict, connection: Callable[[dict], dict | None],
                 page_size: int) -> Iterator[dict]:
        """Yield every node of a relay-style connection, following endCursor."""
        cursor = None
        while True:
            v = {**variables, "count": page_size}
            if cursor:
                v["cursor"] = cursor
            conn = connection(self.post(query, v))
            if not conn:
                return
            for edge in conn["edges"]:
                yield edge["node"]
            if not conn["pageInfo"]["hasNextPage"]:
                return
            cursor = conn["pageInfo"]["endCursor"]
