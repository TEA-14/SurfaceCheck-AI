from contextlib import asynccontextmanager
from starlette.concurrency import run_in_threadpool
import logging
import os
from fastapi import FastAPI, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from .inference import INFERENCE_SLOTS, LIMIT, Model, Prediction, decode


@asynccontextmanager
async def lifespan(app):
    app.state.model = None
    try:
        app.state.model = Model()
    except (OSError, ValueError, EOFError):
        logging.exception("Rebuild and evaluate the trusted local artifact")
    yield
    app.state.model = None


app = FastAPI(title="SurfaceCheck AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def limit_body(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit() or len(size) > 12:
            return JSONResponse({"detail": "A content length is required."}, 411)
        if int(size) > LIMIT + 65536:
            return JSONResponse({"detail": "Maximum image size is 5 MB."}, 413)
    return await call_next(request)


def current():
    if app.state.model is None:
        raise HTTPException(503, "Model unavailable. Check the local artifacts.")
    return app.state.model


@app.get("/health")
def health():
    if app.state.model is None:
        return JSONResponse({"status":"degraded","model_loaded":False},503)
    return {
        "status": "ok" if app.state.model else "degraded",
        "model_loaded": bool(app.state.model),
    }


@app.get("/metrics")
def metrics():
    return current().metrics


@app.get("/model-info")
def info():
    return current().info


@app.post("/predict", response_model=Prediction)
async def predict(request: Request, file: UploadFile):
    form = await request.form()
    if len(form.multi_items()) != 1:
        raise HTTPException(422, "Upload exactly one image.")
    data = await file.read(LIMIT + 1)
    return await run_in_threadpool(classify, data, file.content_type)


def classify(data, mime):
    with INFERENCE_SLOTS:
        return current().predict(decode(data, mime))

