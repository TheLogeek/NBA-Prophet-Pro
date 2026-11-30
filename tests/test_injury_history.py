"""Historical injuries must come from real dated reports, never guesses."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from nba_prophet import injury_history as injuries
from nba_prophet.config import SETTINGS
from nba_prophet.features import FeatureEngineer

REPORT_TEXT = """Injury Report: 01/01/22 05:30 PM
Game Date
Game Time
Matchup
Team
Player Name
Current Status
Reason
01/01/2022
06:30 (ET)
NOP@MIL
Milwaukee Bucks
Antetokounmpo, Thanasis
Out
Injury/Illness - Back; Surgery
Lopez, Brook
Out
Injury/Illness - Back; Surgery
New Orleans Pelicans
Ingram, Brandon
Out
Injury/Illness - Left Achilles; Soreness
Page 1 of 2
"""


def test_parse_report_uses_real_player_status_and_pregame_timestamp() -> None:
    timestamp, entries, game_times = injuries.parse_report_text(REPORT_TEXT)

    assert timestamp == datetime(2022, 1, 1, 17, 30)
    assert game_times[("NO", "MIL")] == "06:30 (ET)"
    assert len(entries) == 3
    first = entries[0]
    assert first.team_abbreviation == "MIL"
    assert first.player == "Antetokounmpo, Thanasis"
    assert first.status == "Out"
    assert first.status_bucket == "out"
    assert "Back; Surgery" in first.reason
    assert {entry.team_abbreviation for entry in entries} == {"MIL", "NO"}


def test_backfill_maps_exact_matchups_and_never_overwrites_existing_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    fake_fetcher = lambda url, cfg: b"real-pdf-bytes"

    history = pd.DataFrame([
        {
            "date": "2022-01-01", "home_team": "Milwaukee Bucks",
            "away_team": "New Orleans Pelicans", "espn_id": "401360358",
        },
        {
            "date": "2022-01-01", "home_team": "Detroit Pistons",
            "away_team": "San Antonio Spurs", "espn_id": "401360359",
        },
    ])

    result = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fake_fetcher
    )

    assert result["mapped_games"] == 1
    assert result["missing_games"] == 1
    assert result["rows_added"] == 3
    assert settings.injury_history_file.exists()
    saved = pd.read_csv(settings.injury_history_file)
    assert set(saved["game_id"].astype(str)) == {"401360358"}
    assert set(saved["team_side"]) == {"home", "away"}
    assert (saved["report_timestamp"] == "2022-01-01T17:30:00").all()
    assert "ak-static.cms.nba.com" in saved["report_url"].iloc[0]

    changed = REPORT_TEXT.replace(
        "Lopez, Brook\nOut",
        "Lopez, Brook\nDoubtful\nNewman, Johnny\nQuestionable",
    )
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: changed)
    repeat = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings,
        resume=False, fetcher=fake_fetcher,
    )
    assert repeat["rows_added"] == 1
    after = pd.read_csv(settings.injury_history_file)
    assert len(after) == len(saved) + 1
    original = after[
        (after["game_id"].astype(str) == "401360358")
        & (after["player"] == "Antetokounmpo, Thanasis")
    ].iloc[0]
    lopez = after[
        (after["game_id"].astype(str) == "401360358")
        & (after["player"] == "Lopez, Brook")
    ].iloc[0]
    assert original["status"] == "Out"
    assert lopez["status"] == "Out"
    assert list(tmp_path.glob("injury_history.backup_*.bak"))


def test_attach_injury_columns_marks_unverified_games(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    history = pd.DataFrame([
        {
            "date": "2022-01-01", "home_team": "Milwaukee Bucks",
            "away_team": "New Orleans Pelicans", "espn_id": "401360358",
        },
    ])
    injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings,
        fetcher=lambda url, cfg: b"real-pdf-bytes",
    )

    frame = pd.DataFrame([
        {"espn_id": "401360358", "date": "2022-01-01"},
        {"espn_id": "unknown-game", "date": "2022-01-01"},
    ])
    merged = injuries.attach_injury_columns(frame, settings)

    verified = merged.iloc[0]
    missing = merged.iloc[1]
    assert verified["home_inj_out"] == 2.0
    assert verified["away_inj_out"] == 1.0
    assert verified["home_inj_report_available"] == 1.0
    assert verified["away_inj_report_available"] == 1.0
    assert missing["home_inj_report_available"] == 0.0
    assert missing["away_inj_report_available"] == 0.0
    assert missing["home_inj_out"] == 0.0


def test_feature_builder_exposes_real_injury_columns(history: pd.DataFrame) -> None:
    sample = history.tail(5).reset_index(drop=True).copy()
    for column in injuries.INJURY_FEATURE_COLUMNS:
        sample[column] = 0.0
    sample["away_inj_out"] = 2.0
    sample["away_inj_doubtful"] = 1.0
    sample["home_inj_report_available"] = 1.0
    sample["away_inj_report_available"] = 1.0

    features = FeatureEngineer().build(sample, sample, interleave=True)
    last = features.iloc[-1]

    assert "home_inj_out" in features.columns
    assert "away_inj_report_available" in features.columns
    assert last["injury_advantage"] == pytest.approx(2.5)
    assert last["injury_pressure"] == pytest.approx(2.5)
    assert last["injury_count_advantage"] == pytest.approx(2.0)
    assert last["injury_report_available"] == 1.0


def _two_day_history() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "date": "2022-01-01", "home_team": "Milwaukee Bucks",
            "away_team": "New Orleans Pelicans", "espn_id": "401360358",
        },
        {
            "date": "2022-01-02", "home_team": "Milwaukee Bucks",
            "away_team": "New Orleans Pelicans", "espn_id": "401360359",
        },
    ])


GROUPED_TIME_REPORT = """Injury Report: 01/01/22 05:30 PM
Game Date
Game Time
Matchup
Team
Player Name
Current Status
Reason
01/01/2022
06:00 (ET)
NOP@MIL
Milwaukee Bucks
Antetokounmpo, Thanasis
Out
Back Surgery
Page 1 of 2
Game Date
Game Time
Matchup
Team
Player Name
Current Status
Reason
CHI@BOS
Boston Celtics
Tatum, Jayson
Out
Ankle Surgery
Detroit Pistons
Stewart, Isaiah
Questionable
Knee
"""


def test_tip_time_group_survives_page_break() -> None:
    _, entries, game_times = injuries.parse_report_text(GROUPED_TIME_REPORT)

    assert set(game_times) == {("NO", "MIL"), ("CHI", "BOS")}
    assert game_times[("NO", "MIL")] == "06:00 (ET)"
    assert game_times[("CHI", "BOS")] == "06:00 (ET)"
    assert len(entries) == 3


def test_repair_recovers_games_from_stored_urls_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: GROUPED_TIME_REPORT)
    urls_seen: list[str] = []

    def fetcher(url: str, cfg: object) -> bytes:
        urls_seen.append(url)
        return b"real-pdf-bytes"

    state = {
        "2022-01-01": {
            "status": "completed",
            "mapped_games": 0,
            "missing_games": 2,
            "report_urls": ["https://example.test/one.pdf"],
            "mapped_game_ids": [],
            "missing_game_ids": ["401360358", "401360359"],
        }
    }
    injuries.save_backfill_state(state, settings)
    history = pd.DataFrame([
        {
            "date": "2022-01-01", "home_team": "Milwaukee Bucks",
            "away_team": "New Orleans Pelicans", "espn_id": "401360358",
        },
        {
            "date": "2022-01-01", "home_team": "Boston Celtics",
            "away_team": "Chicago Bulls", "espn_id": "401360359",
        },
    ])

    result = injuries.repair_injury_gaps(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fetcher
    )
    assert result["recovered_games"] == 2
    assert result["rows_added"] == 4
    assert urls_seen == ["https://example.test/one.pdf"]  # no candidate scanning
    saved = pd.read_csv(settings.injury_history_file)
    assert set(saved["game_id"].astype(str)) == {"401360358", "401360359"}
    updated = injuries.load_backfill_state(settings)
    assert updated["2022-01-01"]["missing_games"] == 0
    assert updated["2022-01-01"]["mapped_games"] == 2

    repeat = injuries.repair_injury_gaps(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fetcher
    )
    assert repeat["recovered_games"] == 0
    assert repeat["rows_added"] == 0
    assert len(pd.read_csv(settings.injury_history_file)) == len(saved)


def test_repair_skips_dates_that_still_have_unrecoverable_games(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: GROUPED_TIME_REPORT)
    calls: list[str] = []

    def fetcher(url: str, cfg: object) -> bytes:
        calls.append(url)
        return b"real-pdf-bytes"

    state = {
        "2022-01-01": {
            "status": "completed", "mapped_games": 0, "missing_games": 1,
            "report_urls": ["https://example.test/one.pdf"],
            "mapped_game_ids": [], "missing_game_ids": ["401360358"],
        }
    }
    injuries.save_backfill_state(state, settings)
    history = pd.DataFrame([{
        "date": "2022-01-01", "home_team": "Milwaukee Bucks",
        "away_team": "New Orleans Pelicans", "espn_id": "401360358",
    }])
    # Report lists no NOP@MIL matchup, so the game is genuinely unrecoverable.
    empty_text = GROUPED_TIME_REPORT.replace("NOP@MIL", "XXX@YYY")
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: empty_text)

    first = injuries.repair_injury_gaps(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fetcher
    )
    assert first["recovered_games"] == 0
    assert first["remaining_dates"] == 0
    assert "All gap dates in this range are finished" in first["message"]

    second = injuries.repair_injury_gaps(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fetcher
    )
    assert second["dates_run"] == 0
    assert len(calls) == 1  # not re-fetched
    assert "All gap dates in this range are finished" in second["message"]


def test_repair_marks_dates_without_stored_urls_as_finished(tmp_path: Path) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    state = {
        "2022-01-01": {
            "status": "no_report", "mapped_games": 0, "missing_games": 1,
            "report_urls": [], "mapped_game_ids": [], "missing_game_ids": ["401360358"],
        }
    }
    injuries.save_backfill_state(state, settings)
    history = pd.DataFrame([{
        "date": "2022-01-01", "home_team": "Milwaukee Bucks",
        "away_team": "New Orleans Pelicans", "espn_id": "401360358",
    }])
    calls: list[str] = []

    def fetcher(url: str, cfg: object) -> bytes:
        calls.append(url)
        return b"real-pdf-bytes"

    result = injuries.repair_injury_gaps(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fetcher
    )
    assert result["failed_dates"] == 1
    assert result["remaining_dates"] == 0
    assert calls == []
    saved = injuries.load_backfill_state(settings)
    assert saved["2022-01-01"]["repaired_at"]

    repeat = injuries.repair_injury_gaps(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=fetcher
    )
    assert repeat["dates_run"] == 0
    assert calls == []


def test_resume_skips_completed_dates_without_refetching_or_duplicates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    calls: list[str] = []

    def counting_fetcher(url: str, cfg: object) -> bytes:
        calls.append(url)
        return b"real-pdf-bytes"

    history = _two_day_history()
    first = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 2), history, settings, fetcher=counting_fetcher
    )
    assert first["rows_added"] == 6
    assert len(calls) == 2  # one successful fetch per date
    before = pd.read_csv(settings.injury_history_file)

    second = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 2), history, settings, fetcher=counting_fetcher
    )
    assert second["resumed_days"] == 2
    assert second["rows_added"] == 0
    assert len(calls) == 2  # no re-fetch at all
    after = pd.read_csv(settings.injury_history_file)
    assert len(after) == len(before)
    state = injuries.load_backfill_state(settings)
    assert state["2022-01-01"]["status"] == "completed"
    assert state["2022-01-02"]["status"] == "completed"


def test_failed_dates_are_retried_on_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    history = pd.DataFrame([{
        "date": "2022-01-01", "home_team": "Milwaukee Bucks",
        "away_team": "New Orleans Pelicans", "espn_id": "401360358",
    }])

    def failing_fetcher(url: str, cfg: object) -> bytes:
        raise RuntimeError("network down")

    first = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=failing_fetcher
    )
    assert first["failed_days"] == 1
    assert first["rows_added"] == 0
    state = injuries.load_backfill_state(settings)
    assert state["2022-01-01"]["status"] == "failed"

    calls: list[str] = []

    def working_fetcher(url: str, cfg: object) -> bytes:
        calls.append(url)
        return b"real-pdf-bytes"

    second = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=working_fetcher
    )
    assert second["resumed_days"] == 0
    assert second["mapped_games"] == 1
    assert second["rows_added"] == 3
    assert len(calls) == 1


def test_max_days_caps_each_run_and_resumes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    history = _two_day_history()
    fetcher = lambda url, cfg: b"real-pdf-bytes"

    first = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 2), history, settings,
        max_days=1, fetcher=fetcher,
    )
    assert first["days_run"] == 1
    assert first["remaining_days"] == 1
    assert first["rows_added"] == 3
    assert "click Backfill again" in first["message"]
    assert set(pd.read_csv(settings.injury_history_file)["game_id"].astype(str)) == {"401360358"}

    second = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 2), history, settings,
        max_days=1, fetcher=fetcher,
    )
    assert second["days_run"] == 1
    assert second["remaining_days"] == 0
    assert second["resumed_days"] == 1
    assert second["rows_added"] == 3
    assert "All dates in this range are finished" in second["message"]
    assert len(pd.read_csv(settings.injury_history_file)) == 6


def test_incremental_writes_survive_an_interrupted_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    history = _two_day_history()
    calls = 0

    def flaky_fetcher(url: str, cfg: object) -> bytes:
        nonlocal calls
        calls += 1
        if calls > 1:  # the second date is interrupted
            raise RuntimeError("interrupted")
        return b"real-pdf-bytes"

    first = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 2), history, settings, fetcher=flaky_fetcher
    )
    assert first["rows_added"] == 3  # first date's rows were saved immediately
    saved = pd.read_csv(settings.injury_history_file)
    assert set(saved["game_id"].astype(str)) == {"401360358"}
    state = injuries.load_backfill_state(settings)
    assert state["2022-01-01"]["status"] == "completed"
    assert state["2022-01-02"]["status"] == "failed"

    def working_fetcher(url: str, cfg: object) -> bytes:
        return b"real-pdf-bytes"

    resumed = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 2), history, settings, fetcher=working_fetcher
    )
    assert resumed["resumed_days"] == 1
    assert resumed["rows_added"] == 3
    after = pd.read_csv(settings.injury_history_file)
    assert len(after) == 6  # both dates' rows, no duplicates


def test_replace_existing_resets_state_and_refetches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    calls: list[str] = []

    def counting_fetcher(url: str, cfg: object) -> bytes:
        calls.append(url)
        return b"real-pdf-bytes"

    history = pd.DataFrame([{
        "date": "2022-01-01", "home_team": "Milwaukee Bucks",
        "away_team": "New Orleans Pelicans", "espn_id": "401360358",
    }])

    injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=counting_fetcher
    )
    assert len(calls) == 1

    result = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings,
        replace_existing=True, fetcher=counting_fetcher,
    )
    assert result["resumed_days"] == 0
    assert result["mapped_games"] == 1
    assert result["rows_added"] == 3
    assert len(calls) == 2
    assert list(tmp_path.glob("injury_backfill_state.backup_*.bak"))


def test_resume_false_refetches_even_completed_dates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path)
    monkeypatch.setattr(injuries, "_pdf_text", lambda _: REPORT_TEXT)
    calls: list[str] = []

    def counting_fetcher(url: str, cfg: object) -> bytes:
        calls.append(url)
        return b"real-pdf-bytes"

    history = pd.DataFrame([{
        "date": "2022-01-01", "home_team": "Milwaukee Bucks",
        "away_team": "New Orleans Pelicans", "espn_id": "401360358",
    }])

    injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings, fetcher=counting_fetcher
    )
    result = injuries.backfill_injury_reports(
        date(2022, 1, 1), date(2022, 1, 1), history, settings,
        resume=False, fetcher=counting_fetcher,
    )
    assert result["resumed_days"] == 0
    assert result["rows_added"] == 0  # still no duplicates thanks to merge
    assert len(calls) == 2  # but it did re-fetch


def test_merge_rows_drops_exact_duplicates() -> None:
    row = {column: "" for column in injuries.INJURY_HISTORY_COLUMNS}
    row.update({
        "game_id": "999", "date": "2022-01-01", "team_side": "away",
        "player": "Collins, Zach", "status": "Out", "status_bucket": "out",
    })
    existing = pd.DataFrame([row], columns=injuries.INJURY_HISTORY_COLUMNS)

    merged, added = injuries._merge_rows(existing, [dict(row)])

    assert added == 0
    assert len(merged) == 1
