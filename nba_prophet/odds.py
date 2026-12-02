"""Optional Odds API enrichment.

The app is fully functional without an API key: ESPN lines are used when
present, and a missing line means *no O/U pick*, never an invented 220.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import Settings, SETTINGS
from .logging_setup import get_logger
from .teams import resolve_team
from .utils import is_finite, to_num

log = get_logger("odds")


class OddsUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class OddsQuote:
    line: float
    over_price: float
    under_price: float
    bookmaker: str
    captured_at: datetime


class OddsClient:
    def __init__(self, settings: Settings = SETTINGS, session: requests.Session | None = None) -> None:
        self.settings = settings
        self.session = session or self._build_session()
        self.session.headers.update({"User-Agent": "NBA-Prophet-Pro/2.0"})

    def _build_session(self) -> requests.Session:
        """Retry read timeouts and transient 5xx, mirroring the ESPN client.

        A single slow response used to drop every game's price for the day.
        """
        session = requests.Session()
        retry = Retry(
            total=self.settings.http_retries,
            connect=self.settings.http_retries,
            read=self.settings.http_retries,
            status=self.settings.http_retries,
            backoff_factor=self.settings.http_backoff,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        return session

    def _redact(self, text: str) -> str:
        """Never let the API key leak through a request/exception message."""
        key = self.settings.odds_api_key
        return text.replace(key, "***") if key else text

    @property
    def enabled(self) -> bool:
        return self.settings.odds_enabled

    def fetch(self, day: date) -> dict[tuple[str, str], OddsQuote]:
        if not self.enabled:
            raise OddsUnavailable("No Odds API key configured")
        # The Odds API expects an ISO-8601 timestamp, not a bare YYYY-MM-DD.
        moment = datetime.combine(day, time(hour=4, minute=0), tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
        try:
            response = self.session.get(
                self.settings.odds_base,
                params={
                    "apiKey": self.settings.odds_api_key,
                    "regions": "us",
                    "markets": "totals",
                    "oddsFormat": "american",
                    "date": moment,
                },
                timeout=self.settings.http_timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            # requests embeds the full URL (including apiKey) in its message;
            # redact it and drop the chained exception so it cannot leak.
            raise OddsUnavailable(
                f"Odds API request failed: {self._redact(str(exc))}"
            ) from None
        if not isinstance(payload, list):
            raise OddsUnavailable(f"Unexpected Odds API payload: {type(payload).__name__}")

        quotes: dict[tuple[str, str], OddsQuote] = {}
        for event in payload:
            home = resolve_team(event.get("home_team"))
            away = resolve_team(event.get("away_team"))
            if not home or not away:
                continue
            for bookmaker in event.get("bookmakers", []):
                for market in bookmaker.get("markets", []):
                    if market.get("key") != "totals":
                        continue
                    outcomes = {str(o.get("name")).lower(): o for o in market.get("outcomes", [])}
                    over, under = outcomes.get("over"), outcomes.get("under")
                    if not over or not under:
                        continue
                    line = to_num(over.get("point"))
                    if line <= 0:
                        continue
                    key = (home.name, away.name)
                    quote = OddsQuote(
                        line=line,
                        over_price=to_num(over.get("price"), -110.0),
                        under_price=to_num(under.get("price"), -110.0),
                        bookmaker=str(bookmaker.get("title") or bookmaker.get("key") or "unknown"),
                        captured_at=datetime.now(timezone.utc),
                    )
                    # Prefer DraftKings, otherwise keep the first valid quote.
                    if key not in quotes or quote.bookmaker.lower() == "draftkings":
                        quotes[key] = quote
                    break
        log.info("Odds API returned %d usable totals quotes", len(quotes))
        return quotes

    def apply(self, games: list[Any], day: date) -> int:
        """Fill missing line/prices on Game objects. Returns games enriched."""
        try:
            quotes = self.fetch(day)
        except OddsUnavailable as exc:
            log.info("Odds enrichment skipped: %s", exc)
            return 0
        updated = 0
        for game in games:
            # ESPN usually supplies the total but not the juice, so a game can
            # have a line with no price. Only skip when all three are present.
            # Use is_finite rather than "is not None": ESPN's parser stores a
            # missing price as NaN, and NaN is not None, which made this guard
            # silently skip every game and leave the saved juice blank.
            if (
                is_finite(game.over_line)
                and is_finite(game.over_price)
                and is_finite(game.under_price)
            ):
                continue
            quote = quotes.get((game.home.name, game.away.name))
            if not quote:
                continue
            # Never graft a price onto a materially different line.
            if is_finite(game.over_line) and abs(game.over_line - quote.line) > 1.0:
                log.info(
                    "Price fill skipped for %s @ %s: line %.1f vs quote %.1f",
                    game.away.name,
                    game.home.name,
                    game.over_line,
                    quote.line,
                )
                continue
            game.over_line = quote.line
            game.over_price = quote.over_price
            game.under_price = quote.under_price
            updated += 1
        return updated
