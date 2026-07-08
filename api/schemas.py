"""Pydantic request/response schemas for the /score API."""
from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    user_id: str = Field(..., examples=["U0042"])
    event_type: str = Field(..., examples=["withdrawal"])
    # --- the 38 model features (exact feature_cols order) ---
    trade_volume_mean: float
    trade_volume_max: float
    trade_volume_std: float
    pnl_mean: float
    pnl_max: float
    pnl_min: float
    amount_mean: float
    amount_max: float
    failed_attempts_sum: float
    failed_attempts_max: float
    click_rate_per_min_mean: float
    click_rate_per_min_max: float
    burst_count_5min_max: float
    burst_count_5min_mean: float
    burst_count_30min_max: float
    burst_count_30min_mean: float
    unique_ips_last_10_logins_max: float
    unique_countries_last_10_logins_max: float
    unique_devices_last_10_logins_max: float
    rolling_failed_attempts_5_max: float
    withdrawal_to_deposit_ratio_max: float
    withdrawal_to_deposit_ratio_mean: float
    trade_vol_zscore_max: float
    trade_vol_zscore_min: float
    amount_zscore_max: float
    session_duration_zscore_min: float
    time_since_last_event_sec_max: float
    time_since_last_event_sec_mean: float
    timezone_gap_hours_max: float
    is_night_trade_mean: float
    account_age_days_max: float
    n_deposit: float
    n_kyc_change: float
    n_login: float
    n_session: float
    n_trade: float
    n_withdrawal: float
    n_events: float

    def features(self) -> dict:
        """Return only the 38 model-feature fields as a dict."""
        d = self.model_dump()
        d.pop("user_id"); d.pop("event_type")
        return d


class TopFeature(BaseModel):
    feature: str
    raw_value: float
    scaled_value: float


class ScoreResponse(BaseModel):
    user_id: str
    event_type: str
    anomaly_score: float
    is_anomaly: bool
    severity: str
    verdict: str
    reasons: list[str]
    top_features: list[TopFeature]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
