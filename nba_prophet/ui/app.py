"""Streamlit entry point: thin pages, explicit actions, no hidden network calls."""

from __future__ import annotations

import time
from datetime import date
from typing import Any, Callable

import pandas as pd
import streamlit as st

from ..config import SETTINGS
from ..domain import Prediction
from ..evaluation import star_rating
from ..logging_setup import get_logger
from ..services import AppService
from .components import (
    calibration_chart,
    confidence_results_chart,
    esc,
    importance_chart,
    inject_css,
    ou_results_chart,
    render_prediction,
    total_comparison_chart,
)

PAGES = ("Predictions", "Model analytics", "Backtesting", "Data & models")
EARLIEST_SEASON_START = min(
    date.fromisoformat(value) for value in SETTINGS.regular_season_starts.values()
)
log = get_logger("ui")


@st.cache_resource(show_spinner=False)
def _service() -> AppService:
    service = AppService(SETTINGS)
    service.bootstrap()
    return service


def run() -> None:
    st.set_page_config(page_title="NBA Prophet Pro", page_icon="🏀", layout="wide")
    inject_css()
    service = _service()
    st.sidebar.title("NBA Prophet Pro")
    st.sidebar.caption("Leakage-safe modelling · honest metrics")
    model_label = service.bundle.version if service.bundle else "Not trained"
    st.sidebar.markdown(f"**Model:** `{esc(model_label)}`")
    st.sidebar.markdown(f"**Odds enrichment:** {'on' if service.odds.enabled else 'off (optional)'}")
    state = service.assess()
    if state.status == "needs_data" and not st.session_state.get("autoscrape_started"):
        st.session_state["autoscrape_started"] = True
        service.start_full_rescrape()
    _render_scrape_status(service)

    page = st.sidebar.radio("Navigate", PAGES)
    if page == PAGES[0]:
        _predictions_page(service)
    elif page == PAGES[1]:
        _analytics_page(service)
    elif page == PAGES[2]:
        _backtest_page(service)
    else:
        _data_page(service)


# ---------------------------------------------------------------------- page: picks


def _predictions_page(service: AppService) -> None:
    st.header("Today's predictions")
    st.caption("MAIN PICK is an Over/Under call only when a real published line exists. No line means no pick.")
    day = st.date_input("Game date", value=date.today(), key="pred_date")
    state = service.assess(day)
    if state.status != "ready" or state.needs_sync:
        with st.container(border=True):
            st.subheader("Startup check")
            st.write(f"**{esc(state.headline)}**")
            for notice in state.notices:
                st.caption(f"• {esc(notice)}")
            st.caption(
                f"Historical games: {state.historical_games} · last game: {esc(state.last_game)} · "
                f"model: {esc(state.model_version)} · cached picks today: {state.predictions_today}"
            )
            st.caption("Use the **Data & models** page to sync results or train when you are ready.")
    st.caption("Long actions also show live progress in the terminal window that started the app.")
    col1, col2 = st.columns([2, 1])
    with col1:
        fetch = st.button("Fetch games & predict", type="primary", width="stretch")
    with col2:
        cached = st.button("Reload cached picks", width="stretch")

    if fetch:
        if not service.is_trained:
            st.error("Train a model first in Data & models.")
            return
        with st.spinner("Fetching games..."):
            games = _act(service.get_todays_games, day=day)
        if not games:
            st.info("No ESPN games are scheduled for this date.")
            return
        finals = [g for g in games if g.is_final]
        live = [g for g in games if g.status == "live"]
        upcoming = [g for g in games if g.status == "scheduled"]
        if finals:
            st.info(f"{len(finals)} game(s) on this date are already final and were skipped.")
        if live:
            st.info(f"{len(live)} game(s) are in progress and were skipped.")
        if not upcoming:
            st.info("No upcoming games to predict.")
            return
        with st.spinner(f"Predicting {len(upcoming)} games..."):
            picks = _act(service.generate_predictions, upcoming, day=day)
        st.session_state["picks"] = picks
        st.session_state["picks_day"] = day
        st.success(f"Generated {len(picks)} predictions.")
    if cached or st.session_state.get("picks_day") != day:
        st.session_state["picks"] = service.load_cached_predictions(day)
        st.session_state["picks_day"] = day

    picks: list[Prediction] = st.session_state.get("picks") or []
    if not picks:
        st.info("No predictions for this date yet. Click 'Fetch games & predict'.")
        return
    calibration = service.backtest_summary().get("calibration", [])
    for pick in _order_picks(picks, "Game time"):
        render_prediction(pick, calibration)


# ------------------------------------------------------------------ page: analytics


def _analytics_page(service: AppService) -> None:
    st.header("Model analytics")
    metrics = service.metrics()
    if not metrics:
        st.info("No trained model yet. Train one from Data & models.")
        return
    splits = metrics.get("splits", {})
    st.caption(
        f"Chronological split: {splits.get('train', '?')} train / {splits.get('validation', '?')} validation / "
        f"{splits.get('test', '?')} test games. Test games are never used for fitting scalers, stacks or calibration."
    )
    rows = []
    for target, values in metrics.items():
        if not isinstance(values, dict) or "mae" not in values:
            continue
        baseline = values.get("baseline_mae", float("nan"))
        rows.append(
            {
                "What we predict": target,
                "Typical miss (pts)": _num(values.get("mae"), 2),
                "Miss on big errors": _num(values.get("rmse"), 2),
                "Skill score": _num(values.get("r2"), 3),
                "Simple guess miss": _num(baseline, 2),
                "Better by (pts)": _num(baseline - values["mae"], 2) if pd.notna(baseline) else "N/A",
                "Games checked": values.get("n", 0),
            }
        )
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    winner = metrics.get("winner", {})
    if winner:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Winner accuracy", _num(winner.get("accuracy") * 100, 1, "%") if winner.get("accuracy") is not None else "N/A")
        c2.metric("Home-only baseline", _num(winner.get("baseline_accuracy") * 100, 1, "%") if winner.get("baseline_accuracy") is not None else "N/A")
        c3.metric("Log loss", _num(winner.get("log_loss"), 3))
        c4.metric("Brier score", _num(winner.get("brier"), 3))
    ou = metrics.get("ou", {})
    if ou:
        st.subheader("Over/under (held-out)")
        st.write(f"Graded games: **{ou.get('graded_games', 0)}**")
        if ou.get("hit_rate") is not None:
            st.write(f"Hit rate: **{_num(ou['hit_rate'] * 100, 1, '%')}** · pushes: {_num(ou.get('push_rate', 0) * 100, 1, '%')}")
            if ou.get("roi_per_100") is not None:
                st.caption(f"Simulated ROI per 100 staked: {_num(ou['roi_per_100'], 2)} (before real-world line movement).")
        else:
            st.info(ou.get("note", "No market lines available for honest O/U grading."))
    st.subheader("Which stats matter most")
    importance = service.feature_importance()
    fig = importance_chart(importance)
    if fig:
        st.plotly_chart(fig, width="stretch")
        if len(importance) > 20:
            with st.expander("See all stats"):
                st.dataframe(pd.DataFrame(importance), hide_index=True, width="stretch")
    else:
        st.info("Feature importance was not recorded for this model version.")
    with st.expander("How to read these numbers"):
        st.markdown(
            "- **Typical miss** is how many points we are off per game on average. Compare it with "
            "**Simple guess miss** (always guessing the league average) — the lower, the better.\n"
            "- **Skill score** compares us to that simple guess. Zero means no better; negative means worse. "
            "Basketball has a lot of luck, so a small positive number is a real achievement.\n"
            "- **Winner accuracy** is how often the favoured team actually won. Compare it with the home-only "
            "baseline next to it.\n"
            "- **Log loss / Brier** measure how sensible our winning chances are; lower is better.\n"
            "- Over/under results are only counted when a real published line was available. No line means no grade and no pick."
        )


# ------------------------------------------------------------------- my bets


def _number_or(value: Any, default: float) -> float:
    number = pd.to_numeric(value, errors="coerce")
    return float(number) if pd.notna(number) else default


def _bets_view(graded: pd.DataFrame) -> pd.DataFrame:
    columns = ["Date", "Slip", "Bet(s)", "Stake", "Result", "Profit", "Note"]
    if graded.empty:
        return pd.DataFrame(columns=columns)
    signs = {"win": "✅ Won", "loss": "❌ Lost", "push": "➖ Push", "pending": "⏳ Pending"}
    rows: list[dict[str, str]] = []
    for _, row in graded.iterrows():
        profit = row.get("profit")
        rows.append(
            {
                "Date": str(row.get("placed_at") or "")[:10],
                "Slip": str(row.get("slip_id") or "")[-6:],
                "Bet(s)": str(row.get("details") or ""),
                "Stake": _num(row.get("stake"), 2),
                "Result": signs.get(str(row.get("result") or ""), "—"),
                "Profit": "N/A" if pd.isna(profit) else _num(profit, 2),
                "Note": str(row.get("note") or ""),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _prediction_choices(service: AppService) -> tuple[pd.DataFrame, list[str]]:
    saved = service.repo.load_predictions()
    if saved.empty:
        return saved, []
    latest = saved.sort_values("prediction_timestamp").drop_duplicates("game_id", keep="last").reset_index(drop=True)
    labels = [
        f"{row['date']} | {row['away_team']} at {row['home_team']}"
        for _, row in latest.iterrows()
    ]
    return latest, labels


def _bet_leg_from_row(
    row: pd.Series,
    bet_type: str,
    selection: str,
    line: float | None,
    odds: float,
) -> dict[str, Any]:
    return {
        "game_id": str(row.get("game_id") or ""),
        "date": str(row.get("date") or ""),
        "home_team": str(row.get("home_team") or ""),
        "away_team": str(row.get("away_team") or ""),
        "bet_type": bet_type,
        "selection": selection,
        "line": line,
        "odds": odds,
        "pred_winner": str(row.get("pred_winner") or ""),
        "pred_total": row.get("pred_total"),
        "model_version": str(row.get("model_version") or ""),
    }


def _single_bet_form(service: AppService, choices: pd.DataFrame, labels: list[str]) -> None:
    with st.form("single_bet_form", clear_on_submit=True):
        index = st.selectbox("Game", range(len(choices)), format_func=lambda i: labels[i], key="single_bet_game")
        row = choices.iloc[index]
        bet_type = st.selectbox("Pick type", ["OVER / UNDER", "Winner"], key="single_bet_type")
        if bet_type == "OVER / UNDER":
            side = st.radio("Side", ["OVER", "UNDER"], horizontal=True, key="single_bet_side")
            line = st.number_input(
                "Line you took",
                value=_number_or(row.get("over_line"), 220.0),
                step=0.5,
                key="single_bet_line",
            )
            price_column = "over_price" if side == "OVER" else "under_price"
            default_odds = _number_or(row.get(price_column), -110.0)
            selection, winner_line = side, line
        else:
            teams = [str(row.get("away_team") or ""), str(row.get("home_team") or "")]
            predicted = str(row.get("pred_winner") or "")
            default_index = teams.index(predicted) if predicted in teams else 0
            selection = st.selectbox("Team to win", teams, index=default_index, key="single_bet_team")
            winner_line = None
            default_odds = -110.0
        odds = st.number_input("American odds", value=default_odds, step=1.0, key="single_bet_odds")
        stake = st.number_input("Stake", min_value=1.0, value=200.0, step=10.0, key="single_bet_stake")
        note = st.text_input("Note (optional)", key="single_bet_note")
        submitted = st.form_submit_button("Save single bet")

    if submitted:
        leg = _bet_leg_from_row(row, bet_type, selection, winner_line, odds)
        slip_id = _act(service.save_bet_slip, [leg], stake, note)
        if slip_id:
            st.success(f"Saved single bet as slip {str(slip_id)[-6:]}.")


def _combined_bet_form(service: AppService, choices: pd.DataFrame, labels: list[str]) -> None:
    with st.form("combined_bet_form", clear_on_submit=True):
        indices = st.multiselect("Games", range(len(choices)), format_func=lambda i: labels[i], key="combined_bet_games")
        legs: list[dict[str, Any]] = []
        if indices:
            st.caption("Choose one pick for each selected game.")
            for index in indices:
                row = choices.iloc[index]
                game_key = str(row.get("game_id") or index)
                st.markdown(f"**{labels[index]}**")
                pick_columns = st.columns([1.4, 1.2, 1, 1])
                with pick_columns[0]:
                    bet_type = st.selectbox("Pick", ["OVER / UNDER", "Winner"], key=f"combined_type_{game_key}")
                if bet_type == "OVER / UNDER":
                    with pick_columns[1]:
                        side = st.selectbox("Side", ["OVER", "UNDER"], key=f"combined_side_{game_key}")
                    with pick_columns[2]:
                        line = st.number_input(
                            "Line", value=_number_or(row.get("over_line"), 220.0), step=0.5,
                            key=f"combined_line_{game_key}",
                        )
                    selection, winner_line = side, line
                    price_column = "over_price" if side == "OVER" else "under_price"
                    default_odds = _number_or(row.get(price_column), -110.0)
                else:
                    teams = [str(row.get("away_team") or ""), str(row.get("home_team") or "")]
                    predicted = str(row.get("pred_winner") or "")
                    default_index = teams.index(predicted) if predicted in teams else 0
                    with pick_columns[1]:
                        selection = st.selectbox("Team", teams, index=default_index, key=f"combined_team_{game_key}")
                    with pick_columns[2]:
                        st.write("")
                    winner_line = None
                    default_odds = -110.0
                with pick_columns[3]:
                    odds = st.number_input("Odds", value=default_odds, step=1.0, key=f"combined_odds_{game_key}")
                legs.append(_bet_leg_from_row(row, bet_type, selection, winner_line, odds))
        stake = st.number_input("Total stake", min_value=1.0, value=200.0, step=10.0, key="combined_bet_stake")
        note = st.text_input("Note (optional)", key="combined_bet_note")
        submitted = st.form_submit_button("Save combined slip")

    if submitted:
        if not legs:
            st.warning("Select at least one game first.")
        else:
            slip_id = _act(service.save_bet_slip, legs, stake, note)
            if slip_id:
                st.success(f"Saved {len(legs)}-leg slip {str(slip_id)[-6:]}.")


def _my_bets_section(service: AppService) -> None:
    st.subheader("My bets")
    st.caption("Log the exact line, odds and stake you played. This stays separate from the model backtest above.")
    summary = service.bet_summary()
    decided = int(summary.get("wins", 0) or 0) + int(summary.get("losses", 0) or 0)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Bets", summary.get("bets", 0))
    c2.metric("Settled", summary.get("settled", 0))
    c3.metric("Wins", f"{summary.get('wins', 0)}/{decided}" if decided else "N/A")
    c4.metric("Profit", _num(summary.get("profit"), 2) if summary.get("profit") is not None else "N/A")

    graded = service.my_bets()
    if not graded.empty:
        st.dataframe(_bets_view(graded), hide_index=True, width="stretch")
        if summary.get("roi_per_100") is not None:
            st.caption(f"Your ROI: {_num(summary['roi_per_100'], 2)} per 100 staked. Pushes are excluded from ROI.")
    else:
        st.info("No bets logged yet.")

    with st.expander("Log a bet"):
        choices, labels = _prediction_choices(service)
        if not labels:
            st.info("No saved predictions to bet on yet. Fetch games first.")
            return
        mode = st.radio("Slip type", ["Single bet", "Combined slip"], horizontal=True, key="bet_slip_mode")
        if mode == "Single bet":
            _single_bet_form(service, choices, labels)
        else:
            _combined_bet_form(service, choices, labels)


# ------------------------------------------------------------------- page: backtest


def _backtest_page(service: AppService) -> None:
    st.header("Backtesting")
    st.caption("Stored predictions are graded against final ESPN results. Games without a line are not graded for O/U.")
    if st.button("Resolve stored predictions", type="primary"):
        with st.spinner("Resolving..."):
            frame = _act(service.run_backtest)
        st.success(f"Backtest cache contains {len(frame)} rows.") if frame is not None else None
    summary = service.backtest_summary()
    ou_graded = int(summary.get("ou_graded", 0) or 0)
    winner_graded = int(summary.get("winner_graded", 0) or 0)
    winner_hits = summary.get("winner_hits")
    if winner_hits is None:  # works with a previously imported evaluation module
        winner_hits = round(float(summary.get("winner_accuracy") or 0.0) * winner_graded)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predictions", summary.get("games", 0))
    c2.metric("Resolved", summary.get("resolved", 0))
    c3.metric(
        "O/U correct",
        f"{int(summary.get('ou_hits', 0) or 0)}/{ou_graded}" if ou_graded else "N/A",
    )
    c4.metric(
        "Winner correct",
        f"{int(winner_hits or 0)}/{winner_graded}" if winner_graded else "N/A",
    )
    if summary.get("roi_per_100") is not None:
        st.caption(f"Simulated ROI: {_num(summary['roi_per_100'], 2)} per 100 staked.")
    calibration_rows = summary.get("calibration", [])
    calibration = calibration_chart(calibration_rows)
    if calibration:
        st.subheader("Calibration")
        st.plotly_chart(calibration, width="stretch")
    graded = _backtest_view(service.repo.load_backtest(), calibration_rows)
    if not graded.empty:
        st.subheader("Graded games")
        st.caption("Scores are grouped as HOME v AWAY, with predicted and actual on separate rows of the header. ✅ correct · ❌ wrong · ➖ push · — no grade. Unresolved predictions are hidden.")
        st.dataframe(graded, hide_index=True, width="stretch")
        results_chart = confidence_results_chart(graded)
        if results_chart:
            st.subheader("Winner results by confidence")
            st.caption("These are the same stars shown on the prediction card. Small samples are noisy.")
            st.plotly_chart(results_chart, width="stretch")

        st.subheader("More result views")
        left, right = st.columns(2)
        with left:
            ou_chart = ou_results_chart(graded)
            if ou_chart:
                st.caption("O/U calls: ✅ correct vs ❌ wrong by OVER/UNDER.")
                st.plotly_chart(ou_chart, width="stretch")
        with right:
            total_chart = total_comparison_chart(graded)
            if total_chart:
                st.caption("Total points: our projection vs the final combined score.")
                st.plotly_chart(total_chart, width="stretch")
    else:
        st.info("No games have a final score to compare yet.")

    _my_bets_section(service)


# --------------------------------------------------------------------- page: system


def _data_page(service: AppService) -> None:
    st.header("Data & models")
    state = service.assess()
    st.info(f"**{esc(state.headline)}**")
    for notice in state.notices:
        st.caption(f"• {esc(notice)}")
    health = service.health()
    c1, c2, c3 = st.columns(3)
    c1.metric("Historical games", health.get("historical_games", 0))
    c2.metric("Last game", health.get("last_game", "N/A"))
    c3.metric("Model", health.get("model_version", "N/A"))
    st.caption(f"Dataset fingerprint: `{esc(health.get('historical_hash', 'none'))}` · odds enrichment: {health.get('odds_enabled')}")
    st.caption("Sync, training and repairs print live progress and timings in the terminal too.")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Sync historical results", type="primary", width="stretch"):
            with st.spinner("Syncing ESPN results..."):
                result = _act(service.sync_history)
            if result:
                st.success(result.message)
        if st.button("Train models", width="stretch"):
            with st.spinner("Training (this takes several minutes)..."):
                bundle = _act(service.train)
            if bundle:
                st.success(f"Training complete - model {esc(bundle.version)}.")

        st.subheader("Historical injuries")
        st.caption(
            "Manual only. Fetches official NBA injury-report PDFs by date into a separate "
            "audited file. Only reports printed before tip-off are used; missing reports are "
            "never filled with fake zeroes. Retrain after a successful backfill."
        )
        injury_col1, injury_col2 = st.columns(2)
        injury_start = injury_col1.date_input(
            "Injury backfill start", value=EARLIEST_SEASON_START, key="injury_backfill_start"
        )
        injury_end = injury_col2.date_input(
            "Injury backfill end", value=date.today(), key="injury_backfill_end"
        )
        replace_injuries = st.checkbox(
            "Replace existing injury history (archives the old file first)",
            key="injury_replace_existing",
        )
        retry_injuries = st.checkbox(
            "Retry already-completed dates (re-fetches them instead of skipping)",
            key="injury_retry_completed",
        )
        max_injury_days = st.number_input(
            "Dates per click (smaller = more reliable)",
            min_value=1, max_value=1000, value=120, step=20, key="injury_max_days",
        )
        st.caption(
            "Each click handles a limited number of dates so it finishes before the "
            "browser connection drops. Dates already finished are skipped; just click "
            "Backfill again until it says all dates are done."
        )
        if st.button("Backfill injury reports", width="stretch"):
            progress_box = st.empty()

            def injury_progress(message: str) -> None:
                progress_box.caption(esc(message))

            with st.spinner("Fetching and parsing official injury PDFs..."):
                result = _act(
                    service.backfill_injury_history,
                    injury_start,
                    injury_end,
                    progress=injury_progress,
                    replace_existing=replace_injuries,
                    resume=not retry_injuries,
                    max_days=int(max_injury_days),
                )
            progress_box.empty()
            if result:
                st.success(result["message"])
                st.caption(f"Audited file: `{esc(result['file'])}`")

        st.markdown("**Repair gaps from the old tip-time parser**")
        st.caption(
            "Re-reads the exact PDFs already recorded for dates with skipped games "
            "and fills only those games. No candidate-file scanning, no new dates."
        )
        repair_dates = st.number_input(
            "Dates per repair click", min_value=1, max_value=1000,
            value=200, step=50, key="injury_repair_max_dates",
        )
        retry_repaired = st.checkbox(
            "Retry already-repaired dates", key="injury_repair_retry",
        )
        if st.button("Repair injury gaps", width="stretch"):
            repair_box = st.empty()

            def repair_progress(message: str) -> None:
                repair_box.caption(esc(message))

            with st.spinner("Re-reading saved injury PDFs..."):
                repaired = _act(
                    service.repair_injury_gaps,
                    injury_start,
                    injury_end,
                    progress=repair_progress,
                    max_dates=int(repair_dates),
                    retry_repaired=retry_repaired,
                )
            repair_box.empty()
            if repaired:
                st.success(repaired["message"])
                st.caption(f"Audited file: `{esc(repaired['file'])}`")

        st.markdown("**Player boxscores for injury severity**")
        st.caption(
            "Manual only. Fetches real ESPN final boxscores into a separate audited file. "
            "Pre-game PPG uses only games that ended before the target game. Retrain after backfilling."
        )
        log_col1, log_col2 = st.columns(2)
        log_start = log_col1.date_input(
            "Player log backfill start", value=EARLIEST_SEASON_START, key="player_logs_start"
        )
        log_end = log_col2.date_input(
            "Player log backfill end", value=date.today(), key="player_logs_end"
        )
        max_log_games = st.number_input(
            "Games per click (smaller = more reliable)",
            min_value=1, max_value=1000, value=150, step=50, key="player_logs_max_games",
        )
        if st.button("Backfill player boxscores", width="stretch"):
            log_box = st.empty()

            def log_progress(message: str) -> None:
                log_box.caption(esc(message))

            with st.spinner("Fetching real ESPN boxscores..."):
                logs_result = _act(
                    service.backfill_player_logs,
                    log_start,
                    log_end,
                    progress=log_progress,
                    max_games=int(max_log_games),
                )
            log_box.empty()
            if logs_result:
                st.success(logs_result["message"])
                st.caption(f"Audited file: `{esc(logs_result['file'])}`")
        st.subheader("Repair old scores")
        st.caption("Fixes scores clipped by the old scraper using data already in the file. No ESPN call — takes seconds.")
        if st.checkbox("I understand the original file will be archived", key="confirm_repair"):
            if st.button("Repair clipped scores", width="stretch"):
                result = _act(service.repair_clipped_scores)
                if result:
                    st.success(result["message"])
                    if result.get("remaining"):
                        st.caption(
                            f"{result['remaining']} game(s) still have an unknown home/away split. "
                            "Their total is correct; only a full re-scrape could recover the individual scores."
                        )
        st.caption("Old caches also contain preseason games. These are noisier and are normally skipped by the scraper.")
        if st.checkbox("I understand preseason games will be removed", key="confirm_preseason"):
            if st.button("Remove preseason games", width="stretch"):
                result = _act(service.drop_preseason_games)
                if result:
                    st.success(result["message"] if result.get("removed") else "No preseason games found.")
    with col2:
        st.subheader("Full re-scrape")
        st.caption("Repairs old clipped scores by rebuilding the dataset from ESPN. Can take over an hour.")
        if st.checkbox("I understand this archives the current dataset", key="confirm_rescrape"):
            if st.button("Start full re-scrape", width="stretch"):
                service.start_full_rescrape()
                st.session_state["scrape_result_dismissed"] = False
                st.rerun()
        st.subheader("Cache management")
        clear_data = st.checkbox("Include historical data", key="clear_hist")
        clear_models = st.checkbox("Include trained models", key="clear_models")
        if st.button("Clear selected cache", width="stretch"):
            removed = service.clear_cache(include_historical=clear_data, include_models=clear_models)
            st.warning(f"Removed {len(removed)} entries. Reload the app after clearing models.")

    with st.expander("Status details"):
        st.json(health.get("status", {}))
    st.caption("Logs: logs/nba_prophet.log · API keys are redacted from every log line.")


# ---------------------------------------------------------------------- helpers


def _render_scrape_status(service: AppService) -> None:
    """Live progress for the long full re-scrape, with periodic reruns."""
    job = service.job
    if job.running:
        placeholder = st.empty()
        while job.running:
            pct = job.progress * 100
            placeholder.warning(
                f"⚠️ **Full ESPN re-scrape in progress — do not close the app.** "
                f"{esc(job.message)} · {pct:.0f}% ({job.current}/{job.total}). "
                f"This can take over an hour on a slow connection."
            )
            time.sleep(3)
            st.rerun()
    if job.done and job.message and not st.session_state.get("scrape_result_dismissed"):
        with st.container(border=True):
            if job.error:
                st.error(f"Full scrape failed: {esc(job.error)}")
            else:
                st.success(f"Full scrape complete: {job.added} games cached.")
            if st.button("Dismiss scrape result", key="dismiss_scrape"):
                st.session_state["scrape_result_dismissed"] = True
                st.rerun()


def _order_picks(picks: list[Prediction], order: str) -> list[Prediction]:
    """Plain-language sort options; games without a time or line sink to the bottom."""
    if order == "Biggest difference from the line":
        return sorted(picks, key=lambda p: (p.line_edge is None, -abs(p.line_edge or 0)))
    if order == "Closest games":
        return sorted(picks, key=lambda p: p.favorite_probability)
    if order == "Most one-sided games":
        return sorted(picks, key=lambda p: -p.favorite_probability)
    def time_key(pick: Prediction) -> tuple[int, float | str]:
        if pick.start_utc is not None:
            return (0, pick.start_utc.timestamp())
        return (1, pick.game_time or "")

    return sorted(picks, key=time_key)


def _act(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # the UI always tells the truth about failures
        log.error("%s failed: %s", getattr(function, "__name__", "Action"), exc)
        st.error(f"{type(exc).__name__}: {exc}")
        return None


def _num(value: Any, digits: int = 1, suffix: str = "") -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "N/A"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return "N/A"


def _star_word(stars: int) -> str:
    return {1: "Toss-up", 2: "Slight", 3: "Moderate", 4: "Strong", 5: "Very strong"}[stars]


def _score_pair(home: Any, away: Any, digits: int = 1) -> str:
    """One compact HOME–AWAY score cell, matching the grouped table header."""
    home_text = _num(home, digits)
    away_text = _num(away, digits)
    if home_text == "N/A" or away_text == "N/A":
        return "—"
    return f"{home_text}–{away_text}"


def _backtest_view(
    frame: pd.DataFrame,
    calibration: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Turn graded rows into a plain-language comparison table."""
    columns = [
        "Date", "Game", "HOME v AWAY\nPRED", "HOME v AWAY\nACTUAL",
        "Total: predicted -> actual", "Line pick", "Line result",
        "Winner: predicted -> actual", "Win confidence", "Winner result",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    graded = frame[frame["is_resolved"].astype(bool)] if "is_resolved" in frame.columns else frame
    rows: list[dict[str, str]] = []
    for _, row in graded.iterrows():
        home = str(row.get("home_team") or "")
        away = str(row.get("away_team") or "")
        actual_home = pd.to_numeric(row.get("actual_home"), errors="coerce")
        actual_away = pd.to_numeric(row.get("actual_away"), errors="coerce")
        actual_total = actual_home + actual_away if pd.notna(actual_home) and pd.notna(actual_away) else None

        line = pd.to_numeric(row.get("line"), errors="coerce")
        pick = str(row.get("over_under") or "").upper()
        if pd.notna(actual_total) and pd.notna(line) and line > 0 and pick in {"OVER", "UNDER"}:
            line_pick = f"{pick} {_num(line, 1)}"
            if actual_total == line:
                line_result = "➖ Push"
            else:
                correct = pd.to_numeric(row.get("ou_correct"), errors="coerce")
                line_result = "✅ Correct" if correct == 1 else "❌ Wrong"
        else:
            line_pick = "— No line"
            line_result = "— No grade"

        home_prob = pd.to_numeric(row.get("home_win_prob"), errors="coerce")
        if pd.notna(home_prob):
            stars = star_rating(float(home_prob), calibration)
            confidence = f"{'★' * stars}{'☆' * (5 - stars)} {_star_word(stars)}"
        else:
            confidence = "—"

        predicted_winner = str(row.get("pred_winner") or "")
        if not predicted_winner and pd.notna(home_prob):
            predicted_winner = home if home_prob >= 0.5 else away
        if pd.notna(actual_home) and pd.notna(actual_away):
            actual_winner = home if actual_home > actual_away else away
        else:
            actual_winner = ""
        if predicted_winner and actual_winner:
            winner_compare = f"{predicted_winner} -> {actual_winner}"
            correct = pd.to_numeric(row.get("winner_correct"), errors="coerce")
            winner_result = "✅ Correct" if correct == 1 else "❌ Wrong"
        else:
            winner_compare = "— No grade"
            winner_result = "—"

        rows.append(
            {
                "Date": str(row.get("date") or ""),
                "Game": f"{away} at {home}" if away or home else "",
                "HOME v AWAY\nPRED": _score_pair(
                    row.get("pred_home_score"), row.get("pred_away_score"), 1
                ),
                "HOME v AWAY\nACTUAL": _score_pair(actual_home, actual_away, 0),
                "Total: predicted -> actual": f"{_num(row.get('pred_total'), 1)} -> {_num(actual_total, 0)}",
                "Line pick": line_pick,
                "Line result": line_result,
                "Winner: predicted -> actual": winner_compare,
                "Win confidence": confidence,
                "Winner result": winner_result,
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("Date", ascending=False).reset_index(drop=True)
