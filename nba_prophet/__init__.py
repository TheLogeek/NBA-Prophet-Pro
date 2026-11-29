"""NBA Prophet Pro — a leakage-safe NBA prediction system.

Public API is intentionally small: use :class:`~nba_prophet.services.AppService`
from the UI, and the specialist modules directly in tests/scripts.
"""

from .config import Settings, SETTINGS

__all__ = ["Settings", "SETTINGS"]
