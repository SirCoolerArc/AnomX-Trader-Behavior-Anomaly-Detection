"""Incremental per-user feature aggregation for the streaming consumer.

Reproduces the offline per-user feature row (common/build_user_features.py)
from a stream of engineered events (rows of week4/features.csv), one user at a
time, so a served model can score a user on every new event.
"""
import math
from collections import defaultdict


class _RunningStats:
    __slots__ = ("n", "s", "ss", "mx", "mn")

    def __init__(self):
        self.n = 0
        self.s = 0.0
        self.ss = 0.0
        self.mx = -math.inf
        self.mn = math.inf

    def add(self, x):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return
        x = float(x)
        self.n += 1
        self.s += x
        self.ss += x * x
        if x > self.mx:
            self.mx = x
        if x < self.mn:
            self.mn = x

    def mean(self):
        return self.s / self.n if self.n else 0.0

    def max(self):
        return self.mx if self.n else 0.0

    def min(self):
        return self.mn if self.n else 0.0

    def std(self):
        # pandas Series.std() is sample std (ddof=1); single value -> NaN -> 0 offline.
        if self.n < 2:
            return 0.0
        var = (self.ss - self.s * self.s / self.n) / (self.n - 1)
        return math.sqrt(var) if var > 0 else 0.0


_AGG_SPEC = {
    "trade_volume":                    ("mean", "max", "std"),
    "pnl":                             ("mean", "max", "min"),
    "amount":                          ("mean", "max"),
    "failed_attempts":                 ("sum", "max"),
    "click_rate_per_min":              ("mean", "max"),
    "burst_count_5min":                ("max", "mean"),
    "burst_count_30min":               ("max", "mean"),
    "unique_ips_last_10_logins":       ("max",),
    "unique_countries_last_10_logins": ("max",),
    "unique_devices_last_10_logins":   ("max",),
    "rolling_failed_attempts_5":       ("max",),
    "withdrawal_to_deposit_ratio":     ("max", "mean"),
    "trade_vol_zscore":                ("max", "min"),
    "amount_zscore":                   ("max",),
    "session_duration_zscore":         ("min",),
    "time_since_last_event_sec":       ("max", "mean"),
    "timezone_gap_hours":              ("max",),
    "is_night_trade":                  ("mean",),
    "account_age_days":                ("max",),
}
_EVENT_TYPES = ["deposit", "kyc_change", "login", "session", "trade", "withdrawal"]


class UserAggregator:
    """Holds per-user running state and produces the offline-compatible vector."""

    def __init__(self, feature_cols):
        self.feature_cols = list(feature_cols)
        self._stats = defaultdict(lambda: {c: _RunningStats() for c in _AGG_SPEC})
        self._sum = defaultdict(lambda: defaultdict(float))
        self._type_counts = defaultdict(lambda: defaultdict(int))
        self._n_events = defaultdict(int)

    def update(self, event: dict) -> str:
        uid = event["user_id"]
        st = self._stats[uid]
        for col in _AGG_SPEC:
            st[col].add(event.get(col))
        fa = event.get("failed_attempts")
        if fa is not None and not (isinstance(fa, float) and math.isnan(fa)):
            self._sum[uid]["failed_attempts"] += float(fa)
        et = event.get("event_type")
        if et in _EVENT_TYPES:
            self._type_counts[uid][et] += 1
        self._n_events[uid] += 1
        return uid

    def vector(self, uid: str):
        st = self._stats[uid]
        vals = {}
        for col, aggs in _AGG_SPEC.items():
            for a in aggs:
                name = f"{col}_{a}"
                if a == "sum":
                    vals[name] = self._sum[uid].get(col, 0.0)
                else:
                    vals[name] = getattr(st[col], a)()
        for et in _EVENT_TYPES:
            vals[f"n_{et}"] = float(self._type_counts[uid].get(et, 0))
        vals["n_events"] = float(self._n_events[uid])
        return [float(vals.get(c, 0.0)) for c in self.feature_cols]
