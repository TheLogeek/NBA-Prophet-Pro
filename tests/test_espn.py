from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from nba_prophet.espn import ESPNClient
from nba_prophet.teams import resolve_team

BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


class FakeSession:
    def __init__(self, payloads: dict[str, dict]) -> None:
        self.payloads = payloads
        self.calls: list[str] = []

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: float | None = None, **_: Any) -> Any:
        self.calls.append(url)
        path = url.removeprefix(BASE).lstrip("/")
        payload = self.payloads.get(path)
        if payload is None:
            raise AssertionError(f"unexpected endpoint {path}")
        return FakeResponse(payload)


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self._payload


def test_scoreboard_parses_live_payload_without_odds(scoreboard_live: dict) -> None:
    client = ESPNClient(session=FakeSession({"scoreboard": scoreboard_live}))  # type: ignore[arg-type]
    games = client.scoreboard(date(2026, 11, 23))
    assert len(games) >= 10
    # Lines are taken only from ESPN's payload — never a fabricated 220.5.
    assert all(game.over_line is None or game.over_line > 0 for game in games)
    assert not any(game.over_line == 220.5 for game in games)
    assert all(game.status == "scheduled" for game in games)
    # UTC 00:00 of the next day is 7pm ET on the requested date.
    assert any(game.date == date(2026, 11, 23) for game in games)
    assert all(game.home_score is None for game in games)


def test_injury_parser_handles_current_schema(injuries_live: dict) -> None:
    client = ESPNClient(session=FakeSession({"injuries": injuries_live}))  # type: ignore[arg-type]
    injuries = client.injuries()
    assert len(injuries) >= 25
    assert all(entry.player and entry.status for group in injuries.values() for entry in group)
    assert sum(len(group) for group in injuries.values()) > 20


def test_finished_game_quarter_and_stats_parsing(fixture_dir: Path) -> None:
    import json

    summary = json.loads((fixture_dir / "summary_final.json").read_text(encoding="utf-8"))
    client = ESPNClient(session=FakeSession({"summary": summary}))  # type: ignore[arg-type]
    game = client.finished_game("401869377", date(2026, 4, 26))
    assert game.is_final
    assert len(game.quarters_home) == 4
    assert len(game.quarters_away) == 4
    assert game.home_score and game.away_score
    row = game.historical_row()
    assert row["home_ht_score"] == sum(row[f"home_q{i}"] for i in (1, 2))
    assert row["home_fg_pct"] > 0


def test_preseason_and_non_nba_opponents_are_skipped(fixture_dir: Path) -> None:
    import json

    from nba_prophet.config import SETTINGS
    from dataclasses import replace

    preseason = json.loads((fixture_dir / "scoreboard_preseason.json").read_text(encoding="utf-8"))
    client = ESPNClient(session=FakeSession({"scoreboard": preseason}))  # type: ignore[arg-type]
    assert client.scoreboard(date(2026, 10, 5)) == []

    inclusive = ESPNClient(settings=replace(SETTINGS, include_preseason=True), session=FakeSession({"scoreboard": preseason}))  # type: ignore[arg-type]
    assert len(inclusive.scoreboard(date(2026, 10, 5))) == 5

    altered = json.loads((fixture_dir / "scoreboard_preseason.json").read_text(encoding="utf-8"))
    altered["events"][0]["competitions"][0]["competitors"][1]["team"] = {
        "id": "9999", "displayName": "Local College All-Stars", "abbreviation": "COL"
    }
    mixed = ESPNClient(settings=replace(SETTINGS, include_preseason=True), session=FakeSession({"scoreboard": altered}))  # type: ignore[arg-type]
    games = mixed.scoreboard(date(2026, 10, 5))
    assert len(games) == 4
    assert all(game.away.id != "9999" for game in games)


def test_team_resolution_never_guesses_empty_string() -> None:
    assert resolve_team("   ") is None
    assert resolve_team("") is None
    assert resolve_team("San Antonio Spurs").id == "24"  # type: ignore[union-attr]
    assert resolve_team(team_id="12").name == "LA Clippers"  # type: ignore[union-attr]
