"""NBA Prophet Pro — application entry point.

The implementation lives in the `nba_prophet` package. This file is kept as a
one-line launcher for `streamlit run main.py` and `run.bat`.
"""

from nba_prophet.ui.app import run

if __name__ == "__main__":
    run()
