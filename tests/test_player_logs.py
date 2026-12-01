"""Phase B severity must come from real prior boxscores, never guesses."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from nba_prophet import player_logs as logs
from nba_prophet.config import SETTINGS


def _payload(name: str, points: float, day: str) -> dict[str, Any]:
    return {
        "boxscore": {
            "players": [{
                "team": {"displayName": "Boston Celtics"},
                "statistics": [{
                    "keys": ["minutes", "points"],
                    "athletes": [{
                        "athlete": {"id": "1", "displayName": name},
                        "stats": ["30", str(points)],
                        "didNotPlay": False,
                    }],
                }],
            }]
        }
    }


def test_parse_summary_reads_real_points_from_fixture() -> None:
    payload = json.loads(
        (Path(__file__).parent / "fixtures" / "summary_final.json").read_text(encoding="utf-8")
    )
    rows = logs.parse_summary(payload, "401359918", date(2021, 11, 1), 2022)

    assert rows
    dean = next(row for row in rows if row["player_name"] == "Dean Wade")
    assert dean["points"] == 7.0
    assert dean["player_id"] == "3912848"
    assert dean["game_id"] == "401359918"


def test_backfill_player_logs_skips_games_already_done(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    history = pd.DataFrame([
        {"date": date(2022, 1, 1), "espn_id": "1", "season": 2022},
        {"date": date(2022, 1, 2), "espn_id": "2", "season": 2022},
    ])
    calls: list[str] = []

    def fetcher(game_id: str) -> dict[str, Any]:
        calls.append(game_id)
        return _payload("Jayson Tatum", 20.0, "2022-01-01")

    first = logs.backfill_player_logs(
        date(2022, 1, 1), date(2022, 1, 2), history, settings, fetcher=fetcher
    )
    assert first["rows_added"] == 2
    assert sorted(calls) == ["1", "2"]
    assert len(pd.read_csv(settings.player_logs_file)) == 2

    def fail_if_called(game_id: str) -> dict[str, Any]:
        raise AssertionError("already-done game was fetched again")

    second = logs.backfill_player_logs(
        date(2022, 1, 1), date(2022, 1, 2), history, settings, fetcher=fail_if_called
    )
    assert second["skipped_games"] == 2
    assert len(pd.read_csv(settings.player_logs_file)) == 2


def test_pregame_ppg_ignores_target_game_and_dnp() -> None:
    frame = pd.DataFrame([
        {"date": "2022-01-01", "game_id": "1", "team": "Boston Celtics", "player_name": "Jayson Tatum", "points": 10.0, "did_not_play": 0},
        {"date": "2022-01-02", "game_id": "2", "team": "Boston Celtics", "player_name": "Jayson Tatum", "points": 20.0, "did_not_play": 0},
        {"date": "2022-01-03", "game_id": "3", "team": "Boston Celtics", "player_name": "Jayson Tatum", "points": 30.0, "did_not_play": 0},
        {"date": "2022-01-04", "game_id": "4", "team": "Boston Celtics", "player_name": "Jayson Tatum", "points": 40.0, "did_not_play": 0},
        {"date": "2022-01-05", "game_id": "5", "team": "Boston Celtics", "player_name": "Jayson Tatum", "points": 99.0, "did_not_play": 0},
        {"date": "2022-01-04", "game_id": "6", "team": "Boston Celtics", "player_name": "Jayson Tatum", "points": 99.0, "did_not_play": 1},
    ])
    team = logs._team_key("Boston Celtics")

    ppg, known = logs.pregame_ppg(frame, "", "Tatum, Jayson", team, date(2022, 1, 5))
    assert known
    assert ppg == 25.0  # (10 + 20 + 30 + 40) / 4; the 99-point target game is excluded

    short = frame[frame["game_id"].isin(["3", "4"])]
    assert logs.pregame_ppg(short, "", "Jayson Tatum", team, date(2022, 1, 5)) == (0.0, False)


def test_attach_severity_columns_uses_known_pregame_ppg(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    rows = []
    for day in range(1, 6):
        for name, points in (("Jayson Tatum", 20.0), ("Jaylen Brown", 10.0)):
            rows.append({
                "game_id": f"p{day}", "date": f"2022-01-0{day}", "season": "2022",
                "team": "Boston Celtics", "player_id": "1", "player_name": name,
                "points": points, "minutes": "35", "did_not_play": 0,
            })
    # A target-night boxscore must never be used.
    rows.append({
        "game_id": "target", "date": "2022-01-06", "season": "2022",
        "team": "Boston Celtics", "player_id": "1", "player_name": "Jayson Tatum",
        "points": 99.0, "minutes": "35", "did_not_play": 0,
    })
    pd.DataFrame(rows).to_csv(settings.player_logs_file, index=False)

    injuries = pd.DataFrame([
        {"game_id": "999", "team_side": "home", "team": "Boston Celtics", "player": "Tatum, Jayson", "status_bucket": "out"},
        {"game_id": "999", "team_side": "away", "team": "Los Angeles Lakers", "player": "Brown, Jaylen", "status_bucket": "questionable"},
    ])
    frame = pd.DataFrame([{
        "espn_id": "999", "date": "2022-01-06", "season": 2022,
        "home_team": "Boston Celtics", "away_team": "Los Angeles Lakers",
    }])

    result = logs.attach_severity_columns(frame, settings, injuries=injuries)
    row = result.iloc[0]
    assert row["home_missing_ppg"] == 20.0
    assert row["home_missing_ppg_weighted"] == 20.0
    assert row["home_star_out"] == 1.0
    assert row["home_ppg_known"] == 1.0
    # The away player's team is deliberately wrong, so no fabricated match is allowed.
    assert row["away_missing_ppg"] == 0.0
    assert row["away_ppg_known"] == 0.0


def _log_rows(name: str, points: float, team: str = "Boston Celtics") -> list[dict[str, Any]]:
    return [
        {
            "game_id": f"p{day}", "date": f"2022-01-0{day}", "season": "2022",
            "team": team, "player_id": "1", "player_name": name,
            "points": points, "minutes": "35", "did_not_play": 0,
        }
        for day in range(1, 6)
    ]


def _target_frame(day: str = "2022-01-06") -> pd.DataFrame:
    return pd.DataFrame([{
        "espn_id": "999", "date": day, "season": 2022,
        "home_team": "Boston Celtics", "away_team": "Los Angeles Lakers",
    }])


def test_attach_severity_uses_unique_surname_fallback(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    pd.DataFrame(_log_rows("Jayson Tatum", 20.0)).to_csv(settings.player_logs_file, index=False)
    injuries = pd.DataFrame([{
        "game_id": "999", "team_side": "home", "team": "Boston Celtics",
        "player": "T. Tatum", "status_bucket": "out",
    }])

    row = logs.attach_severity_columns(_target_frame(), settings, injuries=injuries).iloc[0]

    assert row["home_missing_ppg"] == 20.0
    assert row["home_star_out"] == 1.0


def test_attach_severity_refuses_ambiguous_surname(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    rows = _log_rows("Jayson Tatum", 20.0) + _log_rows("Marcus Tatum", 10.0)
    pd.DataFrame(rows).to_csv(settings.player_logs_file, index=False)
    injuries = pd.DataFrame([{
        "game_id": "999", "team_side": "home", "team": "Boston Celtics",
        "player": "T. Tatum", "status_bucket": "out",
    }])

    row = logs.attach_severity_columns(_target_frame(), settings, injuries=injuries).iloc[0]

    assert row["home_missing_ppg"] == 0.0
    assert row["home_ppg_known"] == 0.0


def test_attach_severity_excludes_dnp_from_ppg(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    rows = _log_rows("Jayson Tatum", 20.0)
    rows.append({
        "game_id": "dnp", "date": "2022-01-05", "season": "2022",
        "team": "Boston Celtics", "player_id": "1", "player_name": "Jayson Tatum",
        "points": 99.0, "minutes": "0", "did_not_play": 1,
    })
    pd.DataFrame(rows).to_csv(settings.player_logs_file, index=False)
    injuries = pd.DataFrame([{
        "game_id": "999", "team_side": "home", "team": "Boston Celtics",
        "player": "Tatum, Jayson", "status_bucket": "out",
    }])

    row = logs.attach_severity_columns(_target_frame(), settings, injuries=injuries).iloc[0]

    assert row["home_missing_ppg"] == 20.0
    assert row["home_missing_minutes"] == 35.0
    assert row["home_minutes_known"] == 1.0


def test_attach_impact_columns_use_minutes_and_team_share(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    rows = []
    for day in range(1, 6):
        for name, points in (("Jayson Tatum", 20.0), ("Jaylen Brown", 10.0)):
            rows.append({
                "game_id": f"p{day}", "date": f"2022-01-0{day}", "season": "2022",
                "team": "Boston Celtics", "player_id": "1", "player_name": name,
                "points": points, "minutes": "35", "did_not_play": 0,
            })
    pd.DataFrame(rows).to_csv(settings.player_logs_file, index=False)
    injuries = pd.DataFrame([{
        "game_id": "999", "team_side": "home", "team": "Boston Celtics",
        "player": "Tatum, Jayson", "status_bucket": "out",
    }])

    row = logs.attach_severity_columns(_target_frame(), settings, injuries=injuries).iloc[0]

    # 35 minutes of a 240-minute regulation game, 20 of the team's 30 points.
    assert row["home_missing_minutes"] == 35.0
    assert row["home_missing_minutes_weighted"] == 35.0
    assert row["home_missing_minutes_share"] == round(35.0 / 240.0, 4)
    assert row["home_missing_points_share"] == round(20.0 / 30.0, 4)
    assert row["home_star_out_minutes"] == 1.0
    assert row["home_minutes_known"] == 1.0


def test_status_bucket_maps_live_espn_statuses_onto_trained_labels() -> None:
    """ESPN sends Day-To-Day and Suspension; both must reach the model.

    The model was trained on Out/Questionable/Probable/Doubtful. Anything the
    live feed calls Day-To-Day is a game-time decision and must not be silently
    dropped; a suspension means the player is definitely unavailable.
    """
    assert logs.status_bucket("Out") == "out"
    assert logs.status_bucket("Questionable") == "questionable"
    assert logs.status_bucket("Probable") == "probable"
    assert logs.status_bucket("Doubtful") == "doubtful"
    assert logs.status_bucket("Day-To-Day") == "questionable"
    assert logs.status_bucket("day to day") == "questionable"
    assert logs.status_bucket("GTD") == "questionable"
    assert logs.status_bucket("Suspension") == "out"
    # Unknown or healthy statuses must stay unmapped, never guessed.
    assert logs.status_bucket("Available") == ""
    assert logs.status_bucket("") == ""


def test_live_injury_frame_feeds_day_to_day_into_severity(tmp_path: Path) -> None:
    """A live Day-To-Day star must produce real severity, not a silent zero."""
    settings = replace(SETTINGS, cache_dir=tmp_path)
    rows = _log_rows("Jayson Tatum", 20.0)  # 5 games, 35 minutes, 20 points
    pd.DataFrame(rows).to_csv(settings.player_logs_file, index=False)

    class _Team:
        name = "Boston Celtics"

    class _Injury:
        player = "Jayson Tatum"
        status = "Day-To-Day"

    class _Game:
        game_id = "999"
        date = "2022-01-06"
        home = _Team()
        away = _Team()
        injuries_home = [_Injury()]
        injuries_away = []

    live = logs.live_injury_frame([_Game()])
    assert live.iloc[0]["status_bucket"] == "questionable"
    row = logs.attach_severity_columns(_target_frame(), settings, injuries=live).iloc[0]

    assert row["home_missing_ppg"] == 20.0
    assert row["home_missing_minutes"] == 35.0
    assert row["home_missing_minutes_weighted"] == round(35.0 * 0.25, 3)
    assert row["home_ppg_known"] == 1.0


def test_team_pregame_points_exclude_target_game() -> None:
    frame = pd.DataFrame([
        {"game_id": "1", "date": "2022-01-01", "season": "2022", "team": "Boston Celtics",
         "player_name": "A", "points": 60.0, "minutes": 30, "did_not_play": 0},
        {"game_id": "1", "date": "2022-01-01", "season": "2022", "team": "Boston Celtics",
         "player_name": "B", "points": 40.0, "minutes": 30, "did_not_play": 0},
        {"game_id": "2", "date": "2022-01-03", "season": "2022", "team": "Boston Celtics",
         "player_name": "A", "points": 55.0, "minutes": 30, "did_not_play": 0},
        {"game_id": "2", "date": "2022-01-03", "season": "2022", "team": "Boston Celtics",
         "player_name": "B", "points": 45.0, "minutes": 30, "did_not_play": 0},
        {"game_id": "target", "date": "2022-01-05", "season": "2022", "team": "Boston Celtics",
         "player_name": "A", "points": 999.0, "minutes": 30, "did_not_play": 0},
    ])
    index = logs._SeverityIndex(frame)
    points, found = index.team_pregame_points(logs._team_key("Boston Celtics"), date(2022, 1, 5))

    assert found
    assert points == 100.0  # (100 + 100) / 2; the 999-point target night is excluded


def test_impact_columns_exclude_target_game_and_respect_status(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    rows = _log_rows("Jayson Tatum", 20.0)
    # Target-night boxscore must never leak into minutes or share.
    rows.append({
        "game_id": "target", "date": "2022-01-06", "season": "2022",
        "team": "Boston Celtics", "player_id": "1", "player_name": "Jayson Tatum",
        "points": 99.0, "minutes": "48", "did_not_play": 0,
    })
    pd.DataFrame(rows).to_csv(settings.player_logs_file, index=False)
    injuries = pd.DataFrame([{
        "game_id": "999", "team_side": "home", "team": "Boston Celtics",
        "player": "Tatum, Jayson", "status_bucket": "questionable",
    }])

    row = logs.attach_severity_columns(_target_frame(), settings, injuries=injuries).iloc[0]

    # Weighted by the questionable status (0.25); the target night is ignored.
    assert row["home_missing_minutes"] == 35.0
    assert row["home_missing_minutes_weighted"] == round(35.0 * 0.25, 3)
    assert row["home_missing_minutes_share"] == round((35.0 / 240.0) * 0.25, 4)
    # Only an outright "out" player can be a minutes-based star absence.
    assert row["home_star_out_minutes"] == 0.0

