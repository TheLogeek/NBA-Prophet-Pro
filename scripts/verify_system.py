"""End-to-end verification of the rebuilt system.

Usage: py scripts/verify_system.py [--train] [--live]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nba_prophet.services import AppService  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true", help="retrain models from the cleaned historical cache")
    parser.add_argument("--live", action="store_true", help="fetch today's ESPN games and predict them")
    args = parser.parse_args()

    started = time.time()
    service = AppService()
    service.bootstrap()
    print("health:", json.dumps(service.health(), indent=2, default=str))

    if args.train:
        bundle = service.train(progress=lambda message: print("[train]", message, flush=True))
        print("metrics:", json.dumps(bundle.metrics, indent=2, default=str))

    if args.live:
        games = service.get_todays_games(date.today(), progress=lambda message: print("[live]", message, flush=True))
        print(f"games fetched: {len(games)}")
        for game in games:
            print(
                f"  {game.game_id} {game.away.abbreviation}@{game.home.abbreviation} "
                f"{game.status} line={game.over_line} injuries={len(game.injuries_home) + len(game.injuries_away)} "
                f"time={game.start_utc}"
            )
        if service.is_trained:
            picks = service.generate_predictions(games, progress=lambda message: print("[predict]", message, flush=True))
            for pick in picks:
                print(
                    f"  PICK {pick.game_id} {pick.away_team} {pick.pred_away_score} @ "
                    f"{pick.pred_home_score} {pick.home_team} total={pick.pred_total} "
                    f"line={pick.over_line} pick={pick.over_under} win={pick.home_win_prob}"
                )
    print(f"elapsed: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
