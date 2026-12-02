from __future__ import annotations

import time
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pandas as pd

from nba_prophet import services as services_module
from nba_prophet.config import SETTINGS
from nba_prophet.services import AppService, SyncResult


def test_full_rescrape_archives_existing_dataset(tmp_path, monkeypatch) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path / "cache", model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    settings.ensure_dirs()
    original = settings.historical_file
    pd.DataFrame({"espn_id": ["old-1"], "date": ["2026-01-01"]}).to_csv(original, index=False)

    service = AppService(settings)
    monkeypatch.setattr(
        service,
        "sync_history",
        lambda **_: SyncResult(added=42, days=1, message="Synced 42 new games"),
    )
    job = service.start_full_rescrape()
    assert job.running or job.done

    deadline = time.time() + 5
    while service.job.running and time.time() < deadline:
        time.sleep(0.05)
    assert service.job.done
    assert service.job.added == 42
    assert not original.exists()
    assert list(settings.cache_dir.glob("historical_data.backup_*.csv"))


def test_train_reports_progress_to_console(tmp_path, monkeypatch, capsys) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path / "cache", model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    service = AppService(settings)
    monkeypatch.setattr(service.repo, "load_historical", lambda: pd.DataFrame({"date": ["2026-01-01"]}))
    monkeypatch.setattr(service.features, "build", lambda *args, **kwargs: pd.DataFrame({"feature": [1.0]}))
    monkeypatch.setattr(services_module, "save_bundle", lambda bundle, settings: None)
    monkeypatch.setattr(services_module, "file_hash", lambda path: "data-hash")
    monkeypatch.setattr(service.repo, "save_status", lambda **kwargs: None)

    class DummyTrainer:
        def train(self, history, features, progress=None) -> SimpleNamespace:
            assert progress is not None
            progress("Training models 1/2 - total: fold 1/1 model 1/1")
            progress("Training models 2/2 - winner classifier")
            return SimpleNamespace(version="v-test", metrics={}, metadata={})

    service.trainer = DummyTrainer()  # type: ignore[assignment]

    bundle = service.train()
    output = capsys.readouterr().out

    assert bundle.version == "v-test"
    assert "TRAIN: Loaded 1 historical game(s)" in output
    assert "50% Training models 1/2" in output
    assert "TRAIN: Training complete - model v-test (" in output


def test_predictions_use_model_scores_without_injury_adjustment(tmp_path, monkeypatch) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path / "cache", model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    service = AppService(settings)
    model_output = {
        "home": [110.0], "away": [100.0], "pred_total_direct": [215.0],
        "ht_home": [55.0], "ht_away": [50.0], "pred_ht_total": [105.0],
        "home_win_prob": [0.6], "agreement": [0.7],
    }
    service.bundle = SimpleNamespace(
        predict_features=lambda X: model_output,
        metrics={"total": {"mae": 15.0}},
        version="test-model",
        targets={"total": SimpleNamespace(direct_weight=0.5)},
    )
    monkeypatch.setattr(service.repo, "load_historical", lambda: pd.DataFrame({"date": ["2020-01-01"]}))
    monkeypatch.setattr(service.features, "build", lambda *args, **kwargs: pd.DataFrame({"feature": [1.0]}))
    monkeypatch.setattr(services_module, "attach_severity_columns", lambda frame, *args, **kwargs: frame)
    monkeypatch.setattr(services_module, "live_injury_frame", lambda games: pd.DataFrame())
    monkeypatch.setattr(service.repo, "save_predictions", lambda rows: None)
    monkeypatch.setattr(service.repo, "save_status", lambda **kwargs: None)

    def team(name: str) -> SimpleNamespace:
        return SimpleNamespace(name=name, abbreviation=name[:3])

    star = SimpleNamespace(status="Out", label="Star Player", is_key=True)
    game = SimpleNamespace(
        date=date(2026, 1, 2),
        home=team("Boston Celtics"),
        away=team("Los Angeles Lakers"),
        game_id="1",
        season=2026,
        injuries_home=[star],
        injuries_away=[star],
        injury_row=lambda: {
            "home_inj_out": 2, "home_inj_doubtful": 0, "home_inj_questionable": 1,
            "home_inj_key_out": 1, "home_inj_notes": "BOS: Star Player Out",
            "away_inj_out": 1, "away_inj_doubtful": 0, "away_inj_questionable": 0,
            "away_inj_key_out": 0, "away_inj_notes": "LAL: Role Player Out",
        },
        market_row=lambda: {},
        over_line=None,
        over_price=None,
        under_price=None,
        start_utc=None,
    )

    prediction = service.generate_predictions([game], day=game.date)[0]

    # Injuries are model inputs only; the old -6 cap must not touch the output.
    assert prediction.injury_adj_home == 0.0
    assert prediction.injury_adj_away == 0.0
    assert prediction.pred_home_score == 110.0
    assert prediction.pred_away_score == 100.0
    assert prediction.pred_total == 212.5  # 0.5 * 215 direct + 0.5 * 210 summed
    # The saved row must keep the same structured injury inputs the model saw.
    row = prediction.to_row()
    assert row["home_inj_out"] == 2
    assert row["home_inj_questionable"] == 1
    assert row["away_inj_out"] == 1
    assert row["home_inj_notes"] == "BOS: Star Player Out"


def test_injury_row_counts_live_statuses_by_trained_bucket() -> None:
    from nba_prophet.domain import Game, Injury
    from nba_prophet.teams import resolve_team

    home = resolve_team("Boston Celtics")
    away = resolve_team("Los Angeles Lakers")
    assert home and away
    game = Game(
        game_id="1",
        date=date(2026, 1, 2),
        home=home,
        away=away,
        injuries_home=[
            Injury(team_id=home.id, player="Day To Day", status="Day-To-Day"),
            Injury(team_id=home.id, player="Out Star", status="Out", is_key=True),
        ],
        injuries_away=[Injury(team_id=away.id, player="Suspended", status="Suspension")],
    )

    row = game.injury_row()
    assert row["home_inj_questionable"] == 1  # Day-To-Day maps to questionable
    assert row["home_inj_out"] == 1
    assert row["home_inj_key_out"] == 1
    assert row["away_inj_out"] == 1  # Suspension maps to out
    assert row["away_inj_questionable"] == 0


def test_backtest_reports_to_console(tmp_path, monkeypatch, capsys) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path / "cache", model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    service = AppService(settings)
    monkeypatch.setattr(service.repo, "load_predictions", lambda: pd.DataFrame())
    monkeypatch.setattr(service.repo, "load_historical", lambda: pd.DataFrame())
    monkeypatch.setattr(services_module, "resolve_predictions", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(service.repo, "load_backtest", lambda: pd.DataFrame({"game_id": ["graded-1"]}))

    frame = service.run_backtest()
    output = capsys.readouterr().out

    assert len(frame) == 1
    assert "BACKTEST: Resolving 0 saved prediction(s)" in output
    assert "BACKTEST: Backtest ready - 1 graded row(s) (" in output


def test_local_repairs_report_to_console(tmp_path, monkeypatch, capsys) -> None:
    settings = replace(SETTINGS, cache_dir=tmp_path / "cache", model_dir=tmp_path / "models", log_dir=tmp_path / "logs")
    service = AppService(settings)
    monkeypatch.setattr(service, "assess", lambda: None)
    monkeypatch.setattr(
        service.repo,
        "repair_clipped_scores",
        lambda: {"repaired": 2, "message": "Repaired 2 games."},
    )
    monkeypatch.setattr(
        service.repo,
        "drop_preseason_games",
        lambda: {"removed": 3, "message": "Removed 3 preseason games."},
    )

    assert service.repair_clipped_scores()["repaired"] == 2
    assert service.drop_preseason_games()["removed"] == 3
    output = capsys.readouterr().out

    assert "REPAIR: Scanning historical cache for clipped scores" in output
    assert "REPAIR: Repaired 2 games. (" in output
    assert "CLEANUP: Scanning historical cache for preseason games" in output
    assert "CLEANUP: Removed 3 preseason games. (" in output
