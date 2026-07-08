"""ForexGuardScorer: the single source of scoring truth.

Loads the served IsolationForest + scaler + feature order once, and turns a dict
of the 38 model features into a full alert payload (score, severity, verdict,
reasons, top features). Used by BOTH the FastAPI layer and the streaming consumer.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import joblib
import numpy as np

from common.io import load_config, resolve

CFG = load_config()
_ART = resolve(CFG["streaming"]["artifacts_dir"])
_SV = CFG["serving"]

# Map a feature (matched by prefix) to a human-readable reason (from mentor spec).
REASON_MAP = [
    ("failed_attempts",                 "Multiple failed login attempts"),
    ("rolling_failed_attempts",         "Multiple failed login attempts"),
    ("withdrawal_to_deposit_ratio",     "Abnormal withdrawal behaviour"),
    ("amount",                          "Unusual transaction amount"),
    ("burst_count",                     "High activity burst detected"),
    ("click_rate_per_min",              "Bot-like activity rate"),
    ("unique_countries",               "Logins from multiple countries"),
    ("unique_ips",                      "Logins from multiple IP addresses"),
    ("unique_devices",                  "Logins from multiple devices"),
    ("timezone_gap",                    "Impossible-travel time-zone jump"),
    ("trade_volume",                    "Unusual trading volume"),
    ("pnl",                             "Unusual profit/loss pattern"),
    ("is_night_trade",                  "Activity at unusual time of day"),
    ("time_since_last_event",           "Unusual activity timing"),
]


def _reason_for(feature_name: str) -> str:
    for prefix, reason in REASON_MAP:
        if feature_name.startswith(prefix):
            return reason
    return "Unusual behavioural signal"


class ForexGuardScorer:
    def __init__(self, artifacts_dir: Path = _ART):
        self.model = joblib.load(Path(artifacts_dir) / "model.joblib")
        self.scaler = joblib.load(Path(artifacts_dir) / "scaler.joblib")
        self.feature_cols = json.loads(
            (Path(artifacts_dir) / "feature_cols.json").read_text())

    # ---- core numeric scoring (identical math to week9/consumer.py) ----
    def _vector(self, features: dict) -> np.ndarray:
        return np.array([float(features.get(c, 0.0)) for c in self.feature_cols],
                        dtype=float)

    def anomaly_score(self, vec: np.ndarray) -> float:
        Xs = self.scaler.transform(vec.reshape(1, -1))
        return float(-self.model.score_samples(Xs)[0])

    def _severity(self, score: float) -> str:
        if score >= _SV["severity_critical"]:
            return "CRITICAL"
        if score >= _SV["severity_high"]:
            return "HIGH"
        if score >= _SV["severity_medium"]:
            return "MEDIUM"
        return "LOW"

    def _top_features(self, vec: np.ndarray, k: int = 3) -> list:
        z = (vec - self.scaler.mean_) / np.sqrt(self.scaler.var_ + 1e-9)
        idx = np.argsort(z)[::-1][:k]
        return [{"feature": self.feature_cols[i],
                 "raw_value": round(float(vec[i]), 4),
                 "scaled_value": round(float(z[i]), 4)} for i in idx]

    # ---- public API ----
    def score(self, features: dict, user_id: str = None,
              event_type: str = None) -> dict:
        vec = self._vector(features)
        score = self.anomaly_score(vec)
        severity = self._severity(score)
        is_anom = score >= _SV["is_anomaly_threshold"]
        top = self._top_features(vec)
        reasons = list(dict.fromkeys(_reason_for(t["feature"]) for t in top))
        return {
            "user_id": user_id,
            "event_type": event_type,
            "anomaly_score": round(score, 4),
            "is_anomaly": is_anom,
            "severity": severity,
            "verdict": "ANOMALY" if is_anom else "NORMAL",
            "reasons": reasons,
            "top_features": top,
        }
