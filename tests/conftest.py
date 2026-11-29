from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from nba_prophet.config import SETTINGS
from nba_prophet.domain import HISTORICAL_COLUMNS

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def fixture_dir() -> Path:
    return ROOT / "tests" / "fixtures"


@pytest.fixture(scope="session")
def scoreboard_live(fixture_dir: Path) -> dict:
    return json.loads((fixture_dir / "scoreboard_live.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def injuries_live(fixture_dir: Path) -> dict:
    return json.loads((fixture_dir / "injuries_live.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def history() -> pd.DataFrame:
    frame = pd.read_csv(SETTINGS.historical_file)
    for column in HISTORICAL_COLUMNS:
        if column not in frame.columns:
            frame[column] = 0
    frame["date"] = pd.to_datetime(frame["date"])
    frame["espn_id"] = frame["espn_id"].astype(str)
    return frame[HISTORICAL_COLUMNS].sort_values("date").reset_index(drop=True)
