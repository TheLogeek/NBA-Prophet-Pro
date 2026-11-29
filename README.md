# NBA Prophet Pro

A Streamlit app that predicts NBA game totals, team scores, halftime scores and win probability from ESPN data. The rebuilt system prioritises three things over feature count: **no leakage in evaluation**, **no silent failures**, and **no invented market data**.

## Quick start (Windows)

```bat
run.bat
```

or manually:

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run main.py
```

The app opens at `http://localhost:8501`.

## What happens at launch

Startup is local-only and instant — it never scrapes ESPN in the background. It inspects the files on disk and reports one of four states:

| State | Meaning | What the app asks you to do |
|---|---|---|
| `needs_data` | `cache/historical_data.csv` missing/empty | A full ESPN re-scrape starts automatically — see the warning panel |
| `needs_training` | Data present, `models/latest.json` missing | Train models from **Data & models** |
| `stale_model` | Dataset changed since the model was trained | Retrain when convenient |
| `ready` | Data + matching model available | Fetch today's games and predict |

On the Predictions page you can fetch today's ESPN scoreboard and generate predictions. Apart from the missing-data case below, network work only happens when you click a button.

### Full re-scrape (long-running)

If the historical cache is missing, launch starts a **full ESPN re-scrape automatically** of the last five seasons. It shows a live progress panel and can take **over an hour** — launch the app when you have that time available.

To repair the old cache, use **Data & models → Repair clipped scores** first. This is offline and takes seconds: the legacy scraper clipped team scores to 70–150 but left the true total intact, so most games can be recovered exactly. The original is archived as `cache/historical_data.before_repair_<timestamp>.csv`. A handful of games where *both* teams were clipped keep their correct total but cannot be split without a boxscore; a full re-scrape is the only way to recover those individual scores.

**Data & models → Remove preseason games** drops the 331 legacy preseason rows still present in old caches (noisy, lower-information games that the current scraper skips). It also archives first, as `cache/historical_data.before_preseason_cleanup_<timestamp>.csv`.

Use **Start full re-scrape** only if you want a completely fresh dataset. It also archives the current file (`cache/historical_data.backup_<timestamp>.csv`) and runs in the background with progress in the UI, but it can take over an hour. Preseason games and games against non-NBA opponents are skipped; you can enable NBA-only preseason with `include_preseason` in `config.py`.

## Training

Use **Data & models → Train models**. It is deliberately a manual action:

- Chronological train / validation / test split at date boundaries.
- Features for game *G* use only games that ended before *G*'s date.
- Scalers are fitted on training rows only; stacking uses out-of-fold predictions; the win-probability calibrator is fitted on a later time slice.
- The saved model carries a dataset fingerprint, full metrics and feature-importance data.
- Training typically takes 10–25 minutes on a laptop; leave the app open while it runs.

If the app is closed mid-training, the previously saved model (if any) remains intact — writes are atomic.

### Terminal progress

Long actions print live progress in the command-line window that launched the app: fetching games, syncing results, full re-scrapes, training, backtesting, repairs and cache clearing. Messages with `done/total` get an ASCII progress bar (for example `[########............] 50%`). In a real terminal the same line updates in place; when output is redirected it prints a new line at most every two seconds. Training reports each model fit as `Training models <done>/<total> - ...`, so a 10–25 minute run is easy to follow.

## Odds, lines and O/U picks

- ESPN is the source of truth for market lines when it publishes them.
- `ODDS_API_KEY` in `.env` is **optional enrichment only**; the app works fully without it. Keys are loaded with `python-dotenv` and redacted from every log line.
- **No line means no over/under pick.** The old code's fabricated 220.5 line and "always UNDER on NaN" behaviour are gone.
- O/U accuracy and ROI are graded only against games where a real line was captured.

## Project layout

```
main.py                    thin Streamlit launcher
nba_prophet/
  config.py                settings, .env loading, paths
  domain.py                Game / Prediction / Injury types
  teams.py                 canonical team registry and resolution
  espn.py                  schema-tolerant ESPN client (retries, ET conversion)
  odds.py                  optional Odds API enrichment
  data.py                  validated, atomic cache storage
  features.py              leakage-safe batched feature builder
  modeling.py              ensemble + stacking + calibration + registry
  evaluation.py            backtest resolution and honest summaries
  services.py              application facade and startup-state machine
  console.py               terminal progress bars and completion lines
  ui/                      Streamlit pages and safe HTML components
tests/                     regression tests with real ESPN payload fixtures
scripts/verify_system.py   end-to-end diagnostic CLI
```

## Verification

```bash
py -m pytest -q
py scripts/verify_system.py --live     # fetch + predict, no training
```

The test suite includes the bugs that broke the previous version: the undefined `demo_mode`, the stale injury schema, future-result leakage in training features, score clipping, and NaN lines being graded as picks.

## What a prediction card means

Cards are deliberately short. Each one answers four main questions, in this order:

1. **MAIN PICK · OVER / UNDER** — the call against a real published line, for example `OVER 220.5`.
2. **PREDICTED TOTAL POINTS** — our single best guess for both teams combined.
3. **PREDICTED WINNER** — the team we expect to win, with home/away stated.
4. **INDIVIDUAL SCORE PREDICTIONS** — the two team scores that add up to the projected total.

**WIN PICK CONFIDENCE** sits between the totals and the individual scores. One star means a toss-up; five stars means a strong favourite. Once backtesting data exists, the stars use the observed hit rate for similar picks rather than the raw model estimate.

A compact **FIRST HALF SCORE PREDICTIONS** block sits under the full-game scores, with each team's halftime score and the first-half total.

Win-chance bars, model agreement, typical-miss ranges and injury notes were removed from the prediction card. They remain available in the model analytics and backtesting sections where they belong.

**No line, no call:** if ESPN publishes no total, the main pick reads `NO PICK`. The app never invents an Over/Under line.

## Backtest results

The Backtesting page shows only games with a final score. Each row compares what we said with what happened:

- **Home predicted / Away predicted / Home actual / Away actual** — separate columns, so each team score is easy to compare.
- **Total: predicted -> actual** — our total beside the real combined score.
- **Line pick** — the Over/Under call we actually made, including the real line.
- **Line result** — ✅ correct, ❌ wrong, ➖ push, or — no grade.
- **Winner: predicted -> actual** — both teams named in plain English.
- **Win confidence** — the same stars shown on the prediction card.
- **Winner result** — ✅ correct or ❌ wrong.

Charts under the table cover the other calls too:

- **Winner results by confidence** — correct/wrong winner picks grouped by star rating.
- **O/U calls** — correct/wrong grouped by OVER vs UNDER.
- **Total points** — our projected total beside the final combined score for each game.

Small samples are noisy.

Raw `actual_home`, `actual_away`, `ou_correct` and `winner_correct` columns are hidden; they remain in the cache only for calculations.

## Interpreting the numbers

- **MAE** is average points missed. Compare it to the printed **baseline MAE** (league average), not to zero.
- **R²** is often low or negative for NBA totals — game outcomes contain substantial irreducible randomness.
- **Log loss / Brier** measure probability quality; calibration is checked on held-out time slices.
- Beating a -110 market line consistently is hard. Treat outputs as analysis, not a guarantee of profit.

## Repo hygiene

`.env`, `cache/`, `models/`, `logs/` and `__pycache__` should not be committed. Secrets are redacted in `logs/nba_prophet.log`, but if your Odds API key was ever committed or shared, rotate it.

## Disclaimer

Predictions are for entertainment and analysis. Gamble responsibly.
