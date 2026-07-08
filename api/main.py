"""AnomX ForexGuard scoring API. Loads the served model once at startup."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

from api.schemas import ScoreRequest, ScoreResponse, HealthResponse
from models.scorer import ForexGuardScorer

_state = {"scorer": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model ONCE at startup. If artifacts are missing, leave scorer None
    # so /health reports model_loaded=false and /score returns 503.
    try:
        _state["scorer"] = ForexGuardScorer()
    except Exception as e:  # noqa: BLE001
        _state["scorer"] = None
        print(f"[api] model load failed: {e}")
    yield
    _state["scorer"] = None


app = FastAPI(title="AnomX ForexGuard API", version="1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=_state["scorer"] is not None)


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    scorer = _state["scorer"]
    if scorer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = scorer.score(req.features(), user_id=req.user_id, event_type=req.event_type)
    return result
