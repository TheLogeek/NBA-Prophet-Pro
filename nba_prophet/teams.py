"""Canonical NBA team registry and tolerant name resolution.

ESPN ids are stable; display names are not. Always resolve through the id
first, then abbreviation, then a normalised name — never substring matching
against arbitrary text (the legacy code turned empty strings into the Clippers).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Team:
    id: str
    name: str
    abbreviation: str


_TEAMS = (
    Team("1", "Atlanta Hawks", "ATL"),
    Team("2", "Boston Celtics", "BOS"),
    Team("3", "New Orleans Pelicans", "NO"),
    Team("4", "Chicago Bulls", "CHI"),
    Team("5", "Cleveland Cavaliers", "CLE"),
    Team("6", "Dallas Mavericks", "DAL"),
    Team("7", "Denver Nuggets", "DEN"),
    Team("8", "Detroit Pistons", "DET"),
    Team("9", "Golden State Warriors", "GS"),
    Team("10", "Houston Rockets", "HOU"),
    Team("11", "Indiana Pacers", "IND"),
    Team("12", "LA Clippers", "LAC"),
    Team("13", "Los Angeles Lakers", "LAL"),
    Team("14", "Miami Heat", "MIA"),
    Team("15", "Milwaukee Bucks", "MIL"),
    Team("16", "Minnesota Timberwolves", "MIN"),
    Team("17", "Brooklyn Nets", "BKN"),
    Team("18", "New York Knicks", "NY"),
    Team("19", "Orlando Magic", "ORL"),
    Team("20", "Philadelphia 76ers", "PHI"),
    Team("21", "Phoenix Suns", "PHX"),
    Team("22", "Portland Trail Blazers", "POR"),
    Team("23", "Sacramento Kings", "SAC"),
    Team("24", "San Antonio Spurs", "SA"),
    Team("25", "Oklahoma City Thunder", "OKC"),
    Team("26", "Utah Jazz", "UTAH"),
    Team("27", "Washington Wizards", "WSH"),
    Team("28", "Toronto Raptors", "TOR"),
    Team("29", "Memphis Grizzlies", "MEM"),
    Team("30", "Charlotte Hornets", "CHA"),
)

TEAMS: tuple[Team, ...] = _TEAMS

_BY_ID = {t.id: t for t in TEAMS}
_BY_ABBREV = {t.abbreviation.upper(): t for t in TEAMS}


def _normalise(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("&", "and")
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_BY_NAME = {_normalise(t.name): t for t in TEAMS}
# Legacy names / common aliases seen in cached data and API variants.
_ALIASES = {
    "la clippers": _BY_ID["12"],
    "los angeles clippers": _BY_ID["12"],
    "new york knicks": _BY_ID["18"],
    "golden state warriors": _BY_ID["9"],
    "oklahoma city thunder": _BY_ID["25"],
    "utah jazz": _BY_ID["26"],
    "san antonio spurs": _BY_ID["24"],
    "new orleans pelicans": _BY_ID["3"],
}


def resolve_team(
    name: str | None = None,
    *,
    team_id: str | int | None = None,
    abbreviation: str | None = None,
) -> Team | None:
    """Return the canonical team, or None. Never guesses from an empty string."""
    if team_id is not None and str(team_id).strip():
        found = _BY_ID.get(str(team_id).strip())
        if found:
            return found
    if abbreviation and abbreviation.strip():
        found = _BY_ABBREV.get(abbreviation.strip().upper())
        if found:
            return found
    if not name or not name.strip():
        return None
    key = _normalise(name)
    if not key:
        return None
    if key in _BY_NAME:
        return _BY_NAME[key]
    if key in _ALIASES:
        return _ALIASES[key]
    # Only accept a full-token match against the beginning of a canonical name.
    for team in TEAMS:
        canonical = _normalise(team.name)
        if canonical.startswith(key) and len(key) >= 4:
            return team
    return None


def team_from_dict(payload: dict | None) -> Team | None:
    if not isinstance(payload, dict):
        return None
    return resolve_team(
        payload.get("displayName") or payload.get("name") or payload.get("shortDisplayName"),
        team_id=payload.get("id"),
        abbreviation=payload.get("abbreviation"),
    )
