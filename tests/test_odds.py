from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
import requests

from nba_prophet.config import Settings
from nba_prophet.domain import Game
from nba_prophet.odds import OddsClient, OddsQuote, OddsUnavailable
from nba_prophet.teams import Team

HOME = Team("5", "Cleveland Cavaliers", "CLE")
AWAY = Team("11", "Indiana Pacers", "IND")
DAY = date(2026, 12, 1)


class DummySession:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}


def _quote(line: float = 237.5, over: float = -110.0, under: float = -108.0) -> OddsQuote:
    return OddsQuote(
        line=line,
        over_price=over,
        under_price=under,
        bookmaker="DraftKings",
        captured_at=datetime.now(timezone.utc),
    )


def _client(quote: OddsQuote) -> OddsClient:
    client = OddsClient(session=DummySession())  # type: ignore[arg-type]
    client.fetch = lambda day: {(HOME.name, AWAY.name): quote}  # type: ignore[assignment]
    return client


def _game(**kwargs) -> Game:
    return Game(game_id="401910068", date=DAY, home=HOME, away=AWAY, **kwargs)


def test_apply_fills_prices_when_espn_only_gave_a_line() -> None:
    # The reported bug: ESPN sets over_line but no over/under price, so the
    # old guard skipped enrichment and prices stayed empty forever.
    client = _client(_quote())
    game = _game(over_line=237.5)
    assert client.apply([game], DAY) == 1
    assert game.over_line == 237.5
    assert game.over_price == -110.0
    assert game.under_price == -108.0


def test_apply_fills_prices_when_espn_reports_nan_juice() -> None:
    # Real ESPN payloads omit juice; the parser stores that as NaN. NaN is not
    # None, so the old guard treated it as present and skipped enrichment.
    client = _client(_quote())
    game = _game(over_line=237.5, over_price=float("nan"), under_price=float("nan"))
    assert client.apply([game], DAY) == 1
    assert game.over_price == -110.0
    assert game.under_price == -108.0


def test_apply_sets_missing_line_and_prices() -> None:
    client = _client(_quote())
    game = _game()
    assert client.apply([game], DAY) == 1
    assert game.over_line == 237.5
    assert game.under_price == -108.0


def test_apply_skips_price_on_mismatched_line() -> None:
    client = _client(_quote(line=230.0))
    game = _game(over_line=237.5)
    assert client.apply([game], DAY) == 0
    assert game.over_price is None


def test_apply_leaves_fully_priced_game_untouched() -> None:
    client = _client(_quote())
    game = _game(over_line=237.5, over_price=-105.0, under_price=-115.0)
    assert client.apply([game], DAY) == 0
    assert game.over_price == -105.0
    assert game.under_price == -115.0


class RaisingSession:
    def __init__(self) -> None:
        self.headers: dict[str, str] = {}

    def get(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        raise requests.exceptions.ReadTimeout("boom for apiKey=SECRET_TEST_KEY")


def test_fetch_error_never_leaks_api_key() -> None:
    settings = Settings(odds_api_key="SECRET_TEST_KEY")
    client = OddsClient(settings=settings, session=RaisingSession())  # type: ignore[arg-type]
    with pytest.raises(OddsUnavailable) as excinfo:
        client.fetch(DAY)
    message = str(excinfo.value)
    assert "SECRET_TEST_KEY" not in message
    assert "***" in message