"""ESPN data client with schema-tolerant parsing and honest failure modes.

Every public method either returns data or raises ESPNError. Nothing silently
returns an empty frame that the UI could mistake for 'no games today'.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import Settings, SETTINGS
from .domain import Game, Injury
from .logging_setup import get_logger
from .teams import team_from_dict
from .utils import is_finite, parse_date, to_num

log = get_logger("espn")


class ESPNError(RuntimeError):
    """Raised when ESPN cannot be reached or returns an unusable payload."""


class ESPNClient:
    def __init__(self, settings: Settings = SETTINGS, session: requests.Session | None = None) -> None:
        self.settings = settings
        self.session = session or self._build_session()
        self.base = settings.espn_base.rstrip("/")

    def _build_session(self) -> requests.Session:
        session = requests.Session()
        retry = Retry(
            total=self.settings.http_retries,
            connect=self.settings.http_retries,
            read=self.settings.http_retries,
            status=self.settings.http_retries,
            backoff_factor=self.settings.http_backoff,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset({"GET"}),
            respect_retry_after_header=True,
            raise_on_status=False,
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        session.headers.update({"User-Agent": "NBA-Prophet-Pro/2.0 (+local prediction tool)", "Accept": "application/json"})
        return session

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base}/{path.lstrip('/')}"
        try:
            response = self.session.get(url, params=params, timeout=self.settings.http_timeout)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ESPNError(f"ESPN request failed for {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ESPNError(f"Unexpected ESPN payload for {path}: {type(payload).__name__}")
        return payload

    # ------------------------------------------------------------------ boxscore

    def summary(self, event_id: str) -> dict[str, Any]:
        """Real final boxscore for one event. Manual backfill use only."""
        return self._get("summary", {"event": str(event_id)})

    # ------------------------------------------------------------------ scoreboard

    def scoreboard(self, day: date | str) -> list[Game]:
        day = parse_date(day)
        payload = self._get("scoreboard", {"dates": day.strftime("%Y%m%d"), "limit": 100})
        events = payload.get("events")
        if not isinstance(events, list):
            raise ESPNError(f"Scoreboard payload for {day} has no events list")
        games: list[Game] = []
        for event in events:
            try:
                game = self._parse_scoreboard_event(event, day)
            except (KeyError, TypeError, ValueError) as exc:
                log.warning("Skipping malformed ESPN event %s: %s", (event or {}).get("id"), exc)
                continue
            if game:
                games.append(game)
        games.sort(key=lambda g: (g.start_utc is None, g.start_utc.timestamp() if g.start_utc else 0.0, g.game_id))
        return games

    def _parse_scoreboard_event(self, event: dict[str, Any], requested_day: date) -> Game | None:
        competitions = event.get("competitions") or []
        if not competitions:
            return None
        comp = competitions[0]
        competitors = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        home_raw, away_raw = competitors.get("home"), competitors.get("away")
        if not home_raw or not away_raw:
            return None
        home, away = team_from_dict(home_raw.get("team")), team_from_dict(away_raw.get("team"))
        if not home or not away:
            log.warning("Unresolved teams in ESPN event %s", event.get("id"))
            return None

        season_type = to_num((event.get("season") or {}).get("type"), 2)
        # Preseason games against non-NBA opponents are skipped implicitly because
        # resolve_team() returns None. NBA-only preseason is skipped by policy.
        if season_type not in (1, 2, 3) or (season_type == 1 and not self.settings.include_preseason):
            return None

        status_info = (comp.get("status") or event.get("status") or {}).get("type") or {}
        state = str(status_info.get("state", "pre")).lower()
        status = "final" if status_info.get("completed") or state == "post" else ("live" if state == "in" else "scheduled")

        start_utc = _parse_iso(event.get("date") or comp.get("date") or comp.get("startDate"))
        game_day = start_utc.astimezone(self.settings.eastern).date() if start_utc else requested_day

        odds = (comp.get("odds") or [None])[0] or {}
        over_line = to_num(odds.get("overUnder") or (odds.get("total") or {}).get("alternateDisplayValue"))
        over_price = to_num(odds.get("overOdds"))
        under_price = to_num(odds.get("underOdds"))

        return Game(
            game_id=str(event.get("id", "")),
            date=game_day,
            home=home,
            away=away,
            status=status,
            season_type=int(season_type),
            start_utc=start_utc,
            home_score=to_num(home_raw.get("score")) if status != "scheduled" else None,
            away_score=to_num(away_raw.get("score")) if status != "scheduled" else None,
            attendance=to_num(comp.get("attendance")),
            neutral_site=bool(comp.get("neutralSite")),
            national_tv=bool(comp.get("broadcasts") or comp.get("broadcast")),
            over_line=over_line if over_line > 0 else None,
            over_price=over_price if is_finite(over_price) else None,
            under_price=under_price if is_finite(under_price) else None,
        )

    # ---------------------------------------------------------------------- summary

    def summary(self, event_id: str) -> dict[str, Any]:
        return self._get("summary", {"event": event_id})

    def enrich_finished_game(self, game: Game) -> Game:
        """Fetch boxscore + quarter scores for a completed game."""
        payload = self.summary(game.game_id)
        header_comps = (payload.get("header") or {}).get("competitions") or []
        comp = header_comps[0] if header_comps else {}
        for competitor in comp.get("competitors", []):
            side = competitor.get("homeAway")
            quarters = tuple(to_num(q.get("displayValue") or q.get("value"), 0.0) for q in competitor.get("linescores", []))
            if side == "home":
                game.quarters_home = quarters
                game.home_score = to_num(competitor.get("score"), game.home_score or 0)
            elif side == "away":
                game.quarters_away = quarters
                game.away_score = to_num(competitor.get("score"), game.away_score or 0)

        team_blocks = (payload.get("boxscore") or {}).get("teams") or []
        for block in team_blocks:
            team = team_from_dict(block.get("team"))
            if not team:
                continue
            stats = {
                str(item.get("name")): to_num(item.get("displayValue"))
                for item in block.get("statistics", [])
                if item.get("name")
            }
            if team.id == game.home.id:
                game.stats_home = stats
            elif team.id == game.away.id:
                game.stats_away = stats
        return game

    def finished_game(self, event_id: str, day: date | None = None) -> Game:
        payload = self.summary(event_id)
        header = payload.get("header") or {}
        comps = header.get("competitions") or []
        comp = comps[0] if comps else {}
        info = (comp.get("status") or {}).get("type") or {}
        if not info.get("completed"):
            raise ESPNError(f"ESPN event {event_id} is not final")
        season_type = to_num((header.get("season") or {}).get("type"), 2)
        if season_type not in (1, 2, 3) or (season_type == 1 and not self.settings.include_preseason):
            raise ESPNError(f"ESPN event {event_id} is a skipped exhibition/preseason game")
        competitors = {c.get("homeAway"): c for c in comp.get("competitors", [])}
        home_raw, away_raw = competitors.get("home"), competitors.get("away")
        if not home_raw or not away_raw:
            raise ESPNError(f"ESPN event {event_id} has no home/away competitors")
        home, away = team_from_dict(home_raw.get("team")), team_from_dict(away_raw.get("team"))
        if not home or not away:
            raise ESPNError(f"ESPN event {event_id} has unresolved teams")
        start = _parse_iso(comp.get("date") or header.get("date"))
        game = Game(
            game_id=str(event_id),
            date=start.astimezone(self.settings.eastern).date() if start else (day or date.today()),
            home=home,
            away=away,
            status="final",
            season_type=int(season_type),
            start_utc=start,
            home_score=to_num(home_raw.get("score"), 0),
            away_score=to_num(away_raw.get("score"), 0),
            attendance=to_num(comp.get("attendance")),
            neutral_site=bool(comp.get("neutralSite")),
        )
        return self.enrich_finished_game(game)

    # --------------------------------------------------------------------- injuries

    def injuries(self) -> dict[str, list[Injury]]:
        """Parse the current (and legacy) ESPN injury payloads."""
        payload = self._get("injuries")
        if str(payload.get("status", "")).lower() not in {"success", ""}:
            raise ESPNError(f"ESPN injuries status={payload.get('status')}")
        raw = payload.get("injuries")

        blocks: list[tuple[dict[str, Any], list[Any]]] = []
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, dict):
                    blocks.append((entry, entry.get("injuries") or []))
        elif isinstance(raw, dict):  # legacy: slug -> team block
            for entry in raw.values():
                if isinstance(entry, dict):
                    team_payload = entry.get("team") or entry
                    blocks.append((team_payload, entry.get("injuries") or []))

        result: dict[str, list[Injury]] = {}
        for team_payload, entries in blocks:
            team = team_from_dict(team_payload)
            if not team:
                continue
            parsed: list[Injury] = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                athlete = entry.get("athlete") or {}
                player = str(athlete.get("displayName") or athlete.get("shortName") or "Unknown").strip()
                details = entry.get("details") or {}
                position = str((athlete.get("position") or {}).get("abbreviation") or "")
                body = " ".join(str(details.get(k, "")) for k in ("location", "side", "type")).strip()
                description = str(entry.get("shortComment") or entry.get("longComment") or "").strip()
                parsed.append(
                    Injury(
                        team_id=team.id,
                        player=player,
                        status=str(entry.get("status") or "Questionable").strip(),
                        position=position,
                        detail=body,
                        description=description,
                        is_key="star" in description.lower() or "starter" in description.lower(),
                    )
                )
            result[team.id] = parsed
        if not result:
            raise ESPNError("ESPN injury payload contained no recognisable teams")
        log.info("Injuries parsed for %d teams (%d players)", len(result), sum(len(v) for v in result.values()))
        return result

    # ------------------------------------------------------------------- bulk fetch

    def fetch_finished_games(
        self,
        start: date,
        end: date,
        known_ids: set[str] | None = None,
        progress: Callable[..., None] | None = None,
    ) -> list[Game]:
        """Fetch all final games in [start, end]. Scoreboard first, boxscores in parallel."""
        known_ids = known_ids or set()
        days: list[date] = []
        cursor = start
        while cursor <= end:
            days.append(cursor)
            cursor += timedelta(days=1)

        finals: list[Game] = []
        failures = 0
        scoreboards_done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(self.scoreboard, day): day for day in days}
            for future in as_completed(futures):
                day = futures[future]
                try:
                    games = future.result()
                except ESPNError as exc:
                    failures += 1
                    log.warning("Scoreboard failed for %s: %s", day, exc)
                else:
                    finals.extend(g for g in games if g.is_final and g.game_id not in known_ids)
                    if self.settings.scrape_pause:
                        time.sleep(self.settings.scrape_pause)
                scoreboards_done += 1
                if progress:
                    progress(scoreboards_done, len(days), "Scanning scoreboards")
        if failures == len(days):
            raise ESPNError(f"All {len(days)} scoreboard requests failed for {start}..{end}")

        finals.sort(key=lambda g: (g.date, g.game_id))
        enriched: list[Game] = []
        failures = 0
        boxscores_done = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(self.finished_game, g.game_id, g.date): g for g in finals}
            for future in as_completed(futures):
                game = futures[future]
                try:
                    enriched.append(future.result())
                except ESPNError as exc:
                    failures += 1
                    log.warning("Boxscore failed for %s: %s", game.game_id, exc)
                boxscores_done += 1
                if progress:
                    progress(boxscores_done, len(finals), "Fetching boxscores")
        if finals and failures == len(finals):
            raise ESPNError("All boxscore requests failed; refusing to report a successful sync")
        if len(enriched) != len(finals):
            log.warning("Synced %d/%d games; %d boxscores failed", len(enriched), len(finals), failures)
        return enriched


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).strip().replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    except ValueError:
        return None
