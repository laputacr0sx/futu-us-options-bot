"""US equity/options market session clock using America/New_York timezone."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# NYSE full-day holidays for 2025-2027 (supplemented optionally via Futu trading-days API)
NYSE_HOLIDAYS: set[date] = {
    # 2025
    date(2025, 1, 1),
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
    date(2025, 7, 4),
    date(2025, 9, 1),
    date(2025, 11, 27),
    date(2025, 12, 25),
    # 2026
    date(2026, 1, 1),
    date(2026, 1, 19),
    date(2026, 2, 16),
    date(2026, 4, 3),
    date(2026, 5, 25),
    date(2026, 6, 19),
    date(2026, 7, 3),
    date(2026, 9, 7),
    date(2026, 11, 26),
    date(2026, 12, 25),
    # 2027
    date(2027, 1, 1),
    date(2027, 1, 18),
    date(2027, 2, 15),
    date(2027, 3, 26),
    date(2027, 5, 31),
    date(2027, 6, 18),
    date(2027, 7, 5),
    date(2027, 9, 6),
    date(2027, 11, 25),
    date(2027, 12, 24),
}


def _parse_hm(hm: str) -> time:
    hh, mm = hm.strip().split(":")
    return time(int(hh), int(mm))


class USMarketClock:
    """DST-aware US market session gate keeping entries away from open/close chaos."""

    def __init__(
        self,
        tz_name: str = "America/New_York",
        entry_start_hm: str = "09:40",
        entry_end_hm: str = "15:50",
        exit_start_hm: str = "09:35",
        exit_end_hm: str = "15:55",
    ) -> None:
        self.tz = ZoneInfo(tz_name)
        self.entry_start = _parse_hm(entry_start_hm)
        self.entry_end = _parse_hm(entry_end_hm)
        self.exit_start = _parse_hm(exit_start_hm)
        self.exit_end = _parse_hm(exit_end_hm)
        self.market_open = time(9, 30)
        self._remote_trading_days: set[date] | None = None

    def set_trading_days_cache(self, days: Iterable[str | date]) -> None:
        parsed: set[date] = set()
        for item in days:
            if isinstance(item, date):
                parsed.add(item)
            else:
                parsed.add(date.fromisoformat(str(item)[:10]))
        self._remote_trading_days = parsed

    def _to_local(self, dt: datetime | None = None) -> datetime:
        if dt is None:
            return datetime.now(self.tz)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=self.tz)
        return dt.astimezone(self.tz)

    def is_trading_day(self, dt: datetime | None = None) -> bool:
        d = self._to_local(dt).date()
        if self._remote_trading_days is not None and d in self._remote_trading_days:
            return True
        if d.weekday() >= 5:
            return False
        return d not in NYSE_HOLIDAYS

    def is_in_entry_window(self, dt: datetime | None = None) -> bool:
        local = self._to_local(dt)
        if not self.is_trading_day(local):
            return False
        t = local.time()
        return self.entry_start <= t <= self.entry_end

    def is_in_exit_window(self, dt: datetime | None = None) -> bool:
        local = self._to_local(dt)
        if not self.is_trading_day(local):
            return False
        t = local.time()
        return self.exit_start <= t <= self.exit_end

    def seconds_until_next_open(self, dt: datetime | None = None) -> float:
        local = self._to_local(dt)
        candidate_date = local.date()
        candidate_dt = datetime.combine(candidate_date, self.market_open, tzinfo=self.tz)
        if self.is_trading_day(candidate_dt) and local < candidate_dt:
            return (candidate_dt - local).total_seconds()
        for _ in range(14):
            candidate_date += timedelta(days=1)
            candidate_dt = datetime.combine(candidate_date, self.market_open, tzinfo=self.tz)
            if self.is_trading_day(candidate_dt):
                return max(0.0, (candidate_dt - local).total_seconds())
        return 3600.0
