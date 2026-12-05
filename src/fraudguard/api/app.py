"""FastAPI application factory.

    uvicorn fraudguard.api.main:app --reload

Set FRAUD_PREDICTION_LOG=logs/predictions.jsonl to log every scored transaction, then check it for
drift with `python -m fraudguard.monitoring --log logs/predictions.jsonl`.
"""

import json
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from .. import __version__
from ..serving import ModelBundle, load_bundle, predict_records
from .schemas import (
    BatchPredictResponse,
    BatchRequest,
    PredictResponse,
    Transaction,
)

logger = logging.getLogger("fraudguard.api")

_THRESHOLD_QUERY = Query(
    None,
    gt=0,
    le=1,
    description="Optional decision threshold for this call. Defaults to the model's cost-tuned threshold.",
)


def create_app(loader: Callable[[], ModelBundle] | None = None) -> FastAPI:
    """`loader` is injectable so tests can serve a tiny model without any MLflow or files."""
    loader = loader or load_bundle

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = None
        app.state.load_error = None
        try:
            app.state.bundle = loader()
            logger.info("Loaded model version %s", app.state.bundle.version)
        except Exception as exc:  # keep the process up so /health can explain what is wrong
            logger.exception("Model failed to load")
            app.state.load_error = f"{type(exc).__name__}: {exc}"
        yield

    app = FastAPI(
        title="fraudguard API",
        version=__version__,
        description="Scores card transactions for fraud with the champion model from the registry.",
        lifespan=lifespan,
    )

    origins = [o.strip() for o in os.environ.get("FRAUD_CORS_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"], allow_headers=["*"])

    log_path = os.environ.get("FRAUD_PREDICTION_LOG", "").strip()

    def log_predictions(records: list[dict], predictions: list[dict], version: str) -> None:
        """Append one JSON line per scored transaction (inputs + output) for drift monitoring."""
        if not log_path:
            return
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as fh:
                for record, pred in zip(records, predictions, strict=True):
                    fh.write(json.dumps({"ts": stamp, "model_version": version, **record, **pred}) + "\n")
        except OSError:  # logging must never break scoring
            logger.exception("Could not write the prediction log")

    def get_bundle(request: Request) -> ModelBundle:
        bundle = request.app.state.bundle
        if bundle is None:
            raise HTTPException(status_code=503, detail=f"Model not loaded: {request.app.state.load_error}")
        return bundle

    @app.get("/")
    def root():
        return {"service": "fraudguard", "version": __version__, "docs": "/docs", "health": "/health"}

    @app.get("/health")
    def health(request: Request):
        bundle = get_bundle(request)
        return {"status": "ok", "model_loaded": True, "model_version": bundle.version}

    @app.get("/model-info")
    def model_info(request: Request):
        bundle = get_bundle(request)
        return {**bundle.info, "threshold": bundle.threshold}

    @app.post("/predict", response_model=PredictResponse)
    def predict(tx: Transaction, request: Request, threshold: float | None = _THRESHOLD_QUERY):
        bundle = get_bundle(request)
        record = tx.model_dump()
        result = predict_records(bundle, [record], threshold)[0]
        log_predictions([record], [result], bundle.version)
        return {**result, "model_version": bundle.version}

    @app.post("/predict/batch", response_model=BatchPredictResponse)
    def predict_batch(payload: BatchRequest, request: Request, threshold: float | None = _THRESHOLD_QUERY):
        bundle = get_bundle(request)
        records = [t.model_dump() for t in payload.transactions]
        predictions = predict_records(bundle, records, threshold)
        log_predictions(records, predictions, bundle.version)
        return {
            "model_version": bundle.version,
            "threshold": predictions[0]["threshold"],
            "count": len(predictions),
            "flagged": sum(p["is_fraud"] for p in predictions),
            "predictions": predictions,
        }

    return app
