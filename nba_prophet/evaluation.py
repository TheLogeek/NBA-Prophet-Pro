"""Backtest resolution and honest performance summaries."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .config import SETTINGS, Settings
from .logging_setup import get_logger
from .utils import to_num

log = get_logger("evaluation")


def resolve_predictions(
    predictions: pd.DataFrame,
    historical: pd.DataFrame,
    settings: Settings = SETTINGS,
) -> pd.DataFrame:
    """Join stored predictions to final results; grade only what can be graded."""
    if predictions.empty:
        return pd.DataFrame()
    p = predictions.copy()
    p["game_id"] = p["game_id"].astype(str)
    h = historical.copy()
    h["espn_id"] = h["espn_id"].astype(str)
    cols = ["espn_id", "home_score", "away_score", "home_ht_score", "away_ht_score"]
    h = h[[c for c in cols if c in h.columns]].rename(
        columns={
            "espn_id": "game_id",
            "home_score": "result_home",
            "away_score": "result_away",
            "home_ht_score": "result_ht_home",
            "away_ht_score": "result_ht_away",
        }
    )
    h = h.drop_duplicates(subset=["game_id"], keep="last")
    merged = p.merge(h, on="game_id", how="left")

    for target, source in (
        ("actual_home", "result_home"),
        ("actual_away", "result_away"),
        ("actual_ht_home", "result_ht_home"),
        ("actual_ht_away", "result_ht_away"),
    ):
        source_values = pd.to_numeric(merged[source], errors="coerce") if source in merged.columns else pd.Series(np.nan, index=merged.index)
        if target in merged.columns:
            merged[target] = pd.to_numeric(merged[target], errors="coerce").fillna(source_values)
        else:
            merged[target] = source_values

    actual_total = merged["actual_home"] + merged["actual_away"]
    line = pd.to_numeric(merged.get("line"), errors="coerce")
    if not isinstance(line, pd.Series):
        line = pd.Series(np.nan, index=merged.index)
    pick = merged.get("over_under", pd.Series("", index=merged.index)).fillna("").astype(str).str.upper()
    has_line = line.notna() & (line > 0) & pick.isin(["OVER", "UNDER"]) & actual_total.notna()
    push = has_line & (actual_total == line)
    merged["ou_correct"] = np.where(
        has_line & ~push,
        np.where(
            (pick == "OVER") & (actual_total > line) | (pick == "UNDER") & (actual_total < line),
            1.0,
            0.0,
        ),
        np.nan,
    )
    home_prob = pd.to_numeric(merged.get("home_win_prob"), errors="coerce")
    has_winner = actual_total.notna() & home_prob.notna()
    predicted_home = home_prob >= 0.5
    actual_home_won = merged["actual_home"] > merged["actual_away"]
    merged["winner_correct"] = np.where(has_winner, (predicted_home == actual_home_won).astype(float), np.nan)

    for name, predicted, actual in (
        ("total_error", "pred_total", actual_total),
        ("home_error", "pred_home_score", merged["actual_home"]),
        ("away_error", "pred_away_score", merged["actual_away"]),
        ("ht_total_error", "pred_ht_total", merged["actual_ht_home"] + merged["actual_ht_away"]),
    ):
        merged[name] = (pd.to_numeric(merged[predicted], errors="coerce") - actual).abs()

    merged["resolved_at"] = datetime.now(timezone.utc).isoformat()
    merged["is_resolved"] = actual_total.notna()
    return merged.drop(columns=[c for c in ("result_home", "result_away", "result_ht_home", "result_ht_away") if c in merged.columns])


def summarize(backtest: pd.DataFrame, settings: Settings = SETTINGS) -> dict[str, Any]:
    if backtest.empty:
        return {"games": 0, "resolved": 0}
    resolved = backtest[backtest["is_resolved"].astype(bool)]
    ou = backtest["ou_correct"].dropna() if "ou_correct" in backtest.columns else pd.Series(dtype=float)
    winners = backtest["winner_correct"].dropna() if "winner_correct" in backtest.columns else pd.Series(dtype=float)
    summary: dict[str, Any] = {
        "games": int(len(backtest)),
        "resolved": int(len(resolved)),
        "ou_graded": int(len(ou)),
        "ou_hits": int(ou.sum()) if len(ou) else 0,
        "ou_hit_rate": float(ou.mean()) if len(ou) else None,
        "winner_graded": int(len(winners)),
        "winner_hits": int(winners.sum()) if len(winners) else 0,
        "winner_accuracy": float(winners.mean()) if len(winners) else None,
        "mae_total": float(backtest["total_error"].dropna().mean()) if "total_error" in backtest.columns else None,
        "mae_home": float(backtest["home_error"].dropna().mean()) if "home_error" in backtest.columns else None,
        "mae_away": float(backtest["away_error"].dropna().mean()) if "away_error" in backtest.columns else None,
    }
    summary["roi_per_100"] = _roi(backtest, ou.index)
    summary["calibration"] = _calibration(backtest)
    return summary


def _roi(frame: pd.DataFrame, graded_index: pd.Index) -> float | None:
    if len(graded_index) == 0:
        return None
    rows = frame.loc[graded_index]
    profits: list[float] = []
    for row in rows.itertuples(index=False):
        line = to_num(getattr(row, "line"), np.nan)
        pick = str(getattr(row, "over_under", "")).upper()
        correct = getattr(row, "ou_correct", np.nan)
        if not np.isfinite(line) or not np.isfinite(correct) or pick not in {"OVER", "UNDER"}:
            continue
        if pick == "OVER":
            odds = to_num(getattr(row, "over_price"), -110.0)
        else:
            odds = to_num(getattr(row, "under_price"), -110.0)
        if not np.isfinite(odds) or odds == 0:
            odds = -110.0
        won = correct == 1.0
        if odds > 0:
            profits.append(odds if won else -100.0)
        else:
            # American negative odds: -110 risks 110 to win 100, so a 100 stake
            # earns 100 * (100 / 110), not 100 / 110.
            profit = (100.0 / abs(odds)) * 100.0
            profits.append(profit if won else -100.0)
    return float(np.mean(profits)) if profits else None


def _calibration(frame: pd.DataFrame) -> list[dict[str, Any]]:
    prob = (
        pd.to_numeric(frame["home_win_prob"], errors="coerce")
        if "home_win_prob" in frame.columns
        else pd.Series(np.nan, index=frame.index)
    )
    correct = (
        pd.to_numeric(frame["winner_correct"], errors="coerce")
        if "winner_correct" in frame.columns
        else pd.Series(np.nan, index=frame.index)
    )
    valid = prob.notna() & correct.notna()
    if valid.sum() < 20:
        return []
    bins = pd.cut(prob[valid], bins=np.linspace(0, 1, 6), include_lowest=True)
    grouped = pd.DataFrame({"bin": bins, "prob": prob[valid], "correct": pd.to_numeric(correct[valid])}).groupby("bin", observed=True)
    return [
        {
            "range": str(name),
            "count": int(len(group)),
            "predicted": float(group["prob"].mean()),
            "actual": float(group["correct"].mean()),
        }
        for name, group in grouped
        if len(group) >= 3
    ]


def star_rating(home_win_prob: float, calibration: list[dict[str, Any]] | None = None) -> int:
    """Rate the strength of a win pick from 1-5 stars.

    `home_win_prob` is a real probability in [0, 1]. When backtest calibration is
    available the *observed* hit rate in that probability band is used instead,
    so stars reflect how often similar picks actually won. A 50/50 game is one
    star; a near-certainty is five. Both sides are handled symmetrically.
    """
    if not np.isfinite(home_win_prob):
        return 1
    p = float(np.clip(home_win_prob, 0.0, 1.0))
    if calibration:
        for bucket in calibration:
            try:
                low, high = (float(x.strip()) for x in str(bucket.get("range", "")).strip("()[]").split(","))
            except (ValueError, AttributeError):
                continue
            if low <= p < high or (high >= 1.0 and p >= high):
                observed = float(bucket.get("actual", p))
                if np.isfinite(observed):
                    p = float(np.clip(observed, 0.0, 1.0))
                break
    # The pick is whichever side is favoured, so use the larger probability.
    strength = max(p, 1.0 - p)
    steps = int(round((strength - 0.5) * 10))  # round avoids float boundary surprises
    return int(np.clip(steps + 1, 1, 5))


# ------------------------------------------------------------------- personal bets


def _decimal_odds(american: Any) -> float:
    odds = to_num(american, -110.0)
    if odds == 0:
        odds = -110.0
    return 1.0 + (odds / 100.0 if odds > 0 else 100.0 / abs(odds))


def _leg_outcome(row: pd.Series, actual_home: float, actual_away: float) -> str:
    if not np.isfinite(actual_home) or not np.isfinite(actual_away):
        return "pending"
    bet_type = str(row.get("bet_type") or "").upper()
    if bet_type == "WINNER":
        actual_winner = str(row.get("home_team") or "") if actual_home > actual_away else str(row.get("away_team") or "")
        return "win" if str(row.get("selection") or "") == actual_winner else "loss"
    if bet_type in {"OVER", "UNDER"}:
        line = to_num(row.get("line"), np.nan)
        if not np.isfinite(line):
            return "pending"
        actual_total = actual_home + actual_away
        if actual_total == line:
            return "push"
        if bet_type == "OVER":
            return "win" if actual_total > line else "loss"
        return "win" if actual_total < line else "loss"
    return "pending"


def grade_bets(
    bets: pd.DataFrame,
    historical: pd.DataFrame,
) -> pd.DataFrame:
    """Grade personally logged bets (singles and combined slips) from final scores.

    This is deliberately separate from the model backtest: it uses the line,
    odds and stake the user actually played, not the app's saved ESPN line.
    """
    columns = ["slip_id", "placed_at", "stake", "legs", "result", "profit", "details", "note"]
    if bets.empty:
        return pd.DataFrame(columns=columns)

    legs = bets.copy()
    legs["game_id"] = legs["game_id"].astype(str)
    h = historical.copy()
    h["game_id"] = h["espn_id"].astype(str)
    h = h[[c for c in ("game_id", "home_score", "away_score") if c in h.columns]].rename(
        columns={"home_score": "result_home", "away_score": "result_away"}
    )
    legs = legs.merge(h, on="game_id", how="left")
    if "leg_no" not in legs.columns:
        legs["leg_no"] = 1

    symbol = {"win": "✅", "loss": "❌", "push": "➖", "pending": "⏳"}
    rows: list[dict[str, Any]] = []
    for slip_id, group in legs.groupby("slip_id", sort=False):
        group = group.sort_values("leg_no")
        outcomes: list[str] = []
        labels: list[str] = []
        for _, leg in group.iterrows():
            result = _leg_outcome(leg, to_num(leg.get("result_home")), to_num(leg.get("result_away")))
            outcomes.append(result)
            if str(leg.get("bet_type") or "").upper() == "WINNER":
                label = str(leg.get("selection") or "Winner")
            else:
                line = to_num(leg.get("line"), np.nan)
                label = f"{str(leg.get('bet_type') or '').upper()} {line:g}" if np.isfinite(line) else str(leg.get("bet_type") or "")
            labels.append(f"{label} {symbol[result]}")

        stake = to_num(group.iloc[0].get("stake"), 0.0)
        if "pending" in outcomes:
            result = "pending"
            profit: float | None = None
        else:
            decisive = [value for value in outcomes if value != "push"]
            if not decisive:
                result = "push"
                profit = 0.0
            elif all(value == "win" for value in decisive):
                odds_product = float(
                    np.prod([
                        _decimal_odds(leg.get("odds"))
                        for _, leg in group.iterrows()
                        if _leg_outcome(leg, to_num(leg.get("result_home")), to_num(leg.get("result_away"))) != "push"
                    ])
                )
                result = "win"
                profit = stake * (odds_product - 1.0)
            else:
                result = "loss"
                profit = -stake

        rows.append(
            {
                "slip_id": str(slip_id),
                "placed_at": str(group.iloc[0].get("placed_at") or ""),
                "stake": stake,
                "legs": int(len(group)),
                "result": result,
                "profit": profit,
                "details": "; ".join(labels),
                "note": str(group.iloc[0].get("note") or ""),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def summarize_bets(graded: pd.DataFrame) -> dict[str, Any]:
    if graded.empty:
        return {"bets": 0, "settled": 0, "wins": 0, "losses": 0, "pushes": 0, "pending": 0}
    results = graded["result"].astype(str)
    wins = int((results == "win").sum())
    losses = int((results == "loss").sum())
    pushes = int((results == "push").sum())
    pending = int((results == "pending").sum())
    stake = float(graded.loc[results.isin(["win", "loss"]), "stake"].sum())
    profit = float(pd.to_numeric(graded.loc[results.isin(["win", "loss", "push"]), "profit"], errors="coerce").fillna(0).sum())
    return {
        "bets": int(len(graded)),
        "settled": wins + losses + pushes,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "pending": pending,
        "stake": stake,
        "profit": profit,
        "roi_per_100": (profit / stake * 100.0) if stake else None,
        "hit_rate": (wins / (wins + losses)) if (wins + losses) else None,
    }
