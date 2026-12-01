"""Safe, deliberately simple rendering helpers.

A prediction card answers four main questions, then adds a compact
first-half score detail:
1. What is the Over/Under call, if a real line exists?
2. What total do we expect?
3. Who do we expect to win?
4. What individual scores produce that total?

The score, total and winner outputs come from separate models. The card labels
that fact and shows a simple signal check; it does not invent a combined
probability. Every external string is HTML-escaped.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..config import SETTINGS, Settings
from ..domain import Prediction
from ..evaluation import star_rating
from ..utils import fmt


def inject_css(settings: Settings = SETTINGS) -> None:
    path = settings.root / "nba_prophet" / "ui" / "styles.css"
    if path.exists():
        st.markdown(f"<style>{path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _confidence_word(stars: int) -> str:
    return {1: "Toss-up", 2: "Slight", 3: "Moderate", 4: "Strong", 5: "Very strong"}[stars]


def game_card(prediction: Prediction, calibration: list[dict[str, Any]] | None = None) -> str:
    """One game with the main answers plus a small first-half detail."""
    line = prediction.over_line
    pick = prediction.over_under
    stars = star_rating(prediction.home_win_prob, calibration)
    star_text = "★" * stars + "☆" * (5 - stars)

    if line is None or pick is None:
        call_value = "NO PICK"
        call_note = "No published total for this game. No Over/Under call is made without a real line."
        call_class = "nb-callout-empty"
    else:
        direction = "OVER" if pick == "OVER" else "UNDER"
        call_value = f"{direction} {esc(fmt(line, 1))}"
        if prediction.pred_total > line:
            relation = "higher"
        elif prediction.pred_total < line:
            relation = "lower"
        else:
            relation = "the same as"
        call_note = f"Our predicted total is {relation} the published line."
        call_class = "nb-callout-live"

    when = esc(prediction.game_time or "Time not listed")
    home = esc(prediction.home_team)
    away = esc(prediction.away_team)

    try:
        score_margin = float(prediction.pred_home_score) - float(prediction.pred_away_score)
    except (TypeError, ValueError):
        score_margin = 0.0
    if abs(score_margin) < 0.05:
        alignment_label, alignment_class = "SCORE TOSS-UP", "neutral"
    elif (score_margin > 0) == (prediction.home_win_prob >= 0.5):
        alignment_label, alignment_class = "ALIGNED", "ok"
    else:
        alignment_label, alignment_class = "MIXED", "mixed"

    return f"""
    <div class="nb-card">
      <div class="nb-head">
        <div>
          <div class="nb-label">GAME</div>
          <div class="nb-match">{away} <span class="nb-vs">at</span> {home}</div>
          <div class="nb-sub">{when} · {esc(prediction.date.isoformat())}</div>
        </div>
      </div>

      <div class="nb-callout {call_class}">
        <div class="nb-label">MAIN PICK · OVER / UNDER</div>
        <div class="nb-callout-value">{call_value}</div>
        <div class="nb-callout-note">{call_note}</div>
      </div>

      <div class="nb-grid">
        <div class="nb-stat">
          <div class="nb-label">PREDICTED TOTAL POINTS</div>
          <div class="nb-stat-value">{esc(fmt(prediction.pred_total, 1))}</div>
          <div class="nb-stat-note">Both teams combined</div>
        </div>
        <div class="nb-stat">
          <div class="nb-label">PREDICTED WINNER</div>
          <div class="nb-stat-value nb-team-value">{esc(prediction.pred_winner)}</div>
          <div class="nb-stat-note">{esc('Home team' if prediction.home_win_prob >= 0.5 else 'Away team')}</div>
        </div>
      </div>

      <div class="nb-confidence">
        <span class="nb-label">WIN PICK CONFIDENCE</span>
        <span class="nb-stars" title="{stars} out of 5 stars">{star_text}</span>
        <span class="nb-confidence-word">{esc(_confidence_word(stars))}</span>
        <span class="nb-confidence-hint">1 star = toss-up · 5 stars = strong favourite</span>
      </div>

      <div class="nb-alignment nb-alignment-{alignment_class}">
        <span class="nb-label">SIGNAL CHECK</span>
        <strong>{alignment_label}</strong>
        <span class="nb-alignment-note">Winner model is primary; score model is separate.</span>
      </div>

      <div class="nb-scores-block">
        <div class="nb-label">INDIVIDUAL SCORE PREDICTIONS</div>
        <div class="nb-score-row">
          <span>{away} <span class="nb-side">(away)</span></span>
          <strong>{esc(fmt(prediction.pred_away_score, 1))}</strong>
        </div>
        <div class="nb-score-row">
          <span>{home} <span class="nb-side">(home)</span></span>
          <strong>{esc(fmt(prediction.pred_home_score, 1))}</strong>
        </div>
        <div class="nb-score-note">Modeled separately; these scores may not sum exactly to the displayed total.</div>
      </div>

      <div class="nb-scores-block nb-half-block">
        <div class="nb-label">FIRST HALF SCORE PREDICTIONS</div>
        <div class="nb-score-row">
          <span>{away} <span class="nb-side">(away)</span></span>
          <strong>{esc(fmt(prediction.pred_ht_away, 1))}</strong>
        </div>
        <div class="nb-score-row">
          <span>{home} <span class="nb-side">(home)</span></span>
          <strong>{esc(fmt(prediction.pred_ht_home, 1))}</strong>
        </div>
        <div class="nb-score-row nb-half-total">
          <span>First-half total</span>
          <strong>{esc(fmt(prediction.pred_ht_total, 1))}</strong>
        </div>
        <div class="nb-score-note">Pre-game estimate, not a live halftime update.</div>
      </div>
    </div>
    """


def prediction_explanation(prediction: Prediction) -> str:
    """Plain-language breakdown of what fed one prediction card.

    This summarises the model's own numbers and the availability inputs it was
    given. It is factual, not a post-hoc story, and it never claims an edge.
    """
    home = prediction.home_team
    away = prediction.away_team
    home_score = float(prediction.pred_home_score)
    away_score = float(prediction.pred_away_score)
    total = float(prediction.pred_total)
    prob = float(prediction.home_win_prob)
    winner = prediction.pred_winner
    winner_prob = prob if winner == home else 1.0 - prob

    parts = [
        f"**Projected score:** {away} {fmt(away_score, 1)} — {home} {fmt(home_score, 1)}",
        (
            f"**Projected total:** {fmt(total, 1)} "
            f"(direct model {fmt(prediction.pred_total_direct, 1)}, "
            f"sum of the two scores {fmt(prediction.pred_total_sum, 1)}; "
            f"agreement {float(prediction.agreement):.0%})."
        ),
    ]

    edge = prediction.line_edge
    if prediction.over_line is not None and prediction.over_under and edge is not None:
        direction = "above" if edge > 0 else "below" if edge < 0 else "level with"
        parts.append(
            f"**Over/Under call:** {prediction.over_under} {fmt(prediction.over_line, 1)} — "
            f"our total is {fmt(abs(edge), 1)} points {direction} the line."
        )
        if prediction.typical_error > 0:
            if abs(edge) <= prediction.typical_error:
                parts.append(
                    f"The gap is inside the model's typical miss "
                    f"(±{fmt(prediction.typical_error, 1)}), so treat this as a lean "
                    "rather than a strong signal."
                )
            else:
                parts.append(
                    f"The gap is larger than the model's typical miss "
                    f"(±{fmt(prediction.typical_error, 1)}), but that alone does not "
                    "make it a validated edge."
                )
    else:
        parts.append(
            "**Over/Under call:** none — no real total was available, so no pick "
            "is invented."
        )

    parts.append(
        f"**Projected winner:** {winner} at {winner_prob:.1%} "
        f"({prediction.pick_strength.lower()})."
    )

    notes = (prediction.injury_notes or "").strip()
    if notes:
        parts.append(
            f"**Availability inputs (learned features, not a fixed penalty):** {notes}"
        )
    else:
        parts.append(
            "**Availability inputs:** no key injuries were listed in the feed for "
            "this game."
        )

    parts.append(
        "**What this is:** a statistical forecast from recent form, schedule and "
        "player availability — not a guarantee, and not a validated betting edge."
    )
    return "\n\n".join(parts)


def render_prediction(prediction: Prediction, calibration: list[dict[str, Any]] | None = None) -> None:
    st.markdown(game_card(prediction, calibration), unsafe_allow_html=True)
    with st.expander(f"Why this prediction? — {prediction.away_team} @ {prediction.home_team}"):
        st.markdown(prediction_explanation(prediction))


def importance_chart(rows: list[dict[str, Any]], limit: int = 20) -> go.Figure | None:
    if not rows:
        return None
    frame = pd.DataFrame(rows).sort_values("importance", ascending=False).head(limit).sort_values("importance")
    fig = go.Figure(
        go.Bar(
            x=frame["importance"],
            y=frame["feature"],
            orientation="h",
            marker_color="#ff6a1a",
            hovertemplate="%{y}: %{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=max(320, len(frame) * 26),
        margin=dict(l=10, r=10, t=10, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dfe6ff",
        xaxis_title="Points of accuracy gained from this stat",
    )
    return fig


def calibration_chart(rows: list[dict[str, Any]]) -> go.Figure | None:
    if not rows:
        return None
    frame = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="#6b7aa4")))
    fig.add_trace(
        go.Scatter(
            x=frame["predicted"], y=frame["actual"], mode="lines+markers", name="What happened",
            marker=dict(size=10, color="#ff6a1a"), line=dict(color="#ff6a1a"),
            customdata=frame["count"], hovertemplate="Said %{x:.0%}<br>Happened %{y:.0%}<br>n=%{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        height=380, margin=dict(l=10, r=10, t=10, b=40), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font_color="#dfe6ff",
        xaxis_title="Chance we gave the home team", yaxis_title="How often the home team actually won",
    )
    return fig


def confidence_results_chart(graded: pd.DataFrame) -> go.Figure | None:
    """Stacked counts of winner calls that were right/wrong by star rating."""
    if graded.empty or "Win confidence" not in graded.columns or "Winner result" not in graded.columns:
        return None
    labels = ["★", "★★", "★★★", "★★★★", "★★★★★"]
    correct = [0] * 5
    wrong = [0] * 5
    for _, row in graded.iterrows():
        stars = str(row.get("Win confidence") or "").count("★")
        if not 1 <= stars <= 5:
            continue
        result = str(row.get("Winner result") or "").lower()
        if "correct" in result:
            correct[stars - 1] += 1
        elif "wrong" in result:
            wrong[stars - 1] += 1
    if sum(correct) + sum(wrong) == 0:
        return None

    fig = go.Figure()
    fig.add_bar(x=labels, y=correct, name="Correct", marker_color="#2ecc71", hovertemplate="%{x} stars<br>Correct: %{y}<extra></extra>")
    fig.add_bar(x=labels, y=wrong, name="Wrong", marker_color="#e74c3c", hovertemplate="%{x} stars<br>Wrong: %{y}<extra></extra>")
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=40),
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dfe6ff",
        xaxis_title="Win pick confidence",
        yaxis_title="Graded games",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def ou_results_chart(graded: pd.DataFrame) -> go.Figure | None:
    """Stacked counts of O/U calls that were right/wrong by pick direction."""
    if graded.empty or "Line pick" not in graded.columns or "Line result" not in graded.columns:
        return None
    labels = ["OVER", "UNDER"]
    correct = [0, 0]
    wrong = [0, 0]
    push = [0, 0]
    for _, row in graded.iterrows():
        direction = str(row.get("Line pick") or "").split()[0].upper()
        if direction not in labels:
            continue
        index = labels.index(direction)
        result = str(row.get("Line result") or "").lower()
        if "correct" in result:
            correct[index] += 1
        elif "wrong" in result:
            wrong[index] += 1
        elif "push" in result:
            push[index] += 1
    if sum(correct) + sum(wrong) + sum(push) == 0:
        return None

    fig = go.Figure()
    fig.add_bar(x=labels, y=correct, name="Correct", marker_color="#2ecc71", hovertemplate="%{x}<br>Correct: %{y}<extra></extra>")
    fig.add_bar(x=labels, y=wrong, name="Wrong", marker_color="#e74c3c", hovertemplate="%{x}<br>Wrong: %{y}<extra></extra>")
    if any(push):
        fig.add_bar(x=labels, y=push, name="Push", marker_color="#6b7aa4", hovertemplate="%{x}<br>Push: %{y}<extra></extra>")
    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=10, b=40),
        barmode="stack",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dfe6ff",
        xaxis_title="Line pick",
        yaxis_title="Graded games",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def total_comparison_chart(graded: pd.DataFrame) -> go.Figure | None:
    """Side-by-side projected and actual combined points, one row per game."""
    if graded.empty or "Total: predicted -> actual" not in graded.columns or "Game" not in graded.columns:
        return None
    rows: list[dict[str, Any]] = []
    for _, row in graded.iterrows():
        parts = [part.strip() for part in str(row.get("Total: predicted -> actual") or "").split("->")]
        if len(parts) != 2:
            continue
        predicted = pd.to_numeric(pd.Series([parts[0]]), errors="coerce").iloc[0]
        actual = pd.to_numeric(pd.Series([parts[1]]), errors="coerce").iloc[0]
        if pd.notna(predicted) and pd.notna(actual):
            rows.append({"Game": str(row.get("Game") or ""), "Predicted": predicted, "Actual": actual})
    if not rows:
        return None

    frame = pd.DataFrame(rows)
    fig = go.Figure()
    fig.add_bar(
        y=frame["Game"], x=frame["Predicted"], name="Predicted", orientation="h",
        marker_color="#ff6a1a", hovertemplate="Predicted: %{x:.1f}<extra></extra>",
    )
    fig.add_bar(
        y=frame["Game"], x=frame["Actual"], name="Actual", orientation="h",
        marker_color="#6b7aa4", hovertemplate="Actual: %{x:.0f}<extra></extra>",
    )
    fig.update_layout(
        height=max(280, len(frame) * 72),
        margin=dict(l=10, r=10, t=10, b=40),
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#dfe6ff",
        xaxis_title="Combined points",
        yaxis=dict(autorange="reversed"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig
