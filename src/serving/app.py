"""The inference API.   uv run uvicorn src.serving.app:app --reload     (then open http://127.0.0.1:8000/docs)

Reads one model bundle (src/serving/bundle.py) at startup. Settings come from environment variables:

    BUNDLE_DIR       where the bundle is                      (default: <repo>/bundle)
    MIN_SKILLS       known skills required per request        (default: 5, as in the product spec)
    LOW_CONFIDENCE   top-1 confidence below this → low_confidence = true   (default: 0.2)
    CORS_ORIGINS     comma-separated origins allowed to call the API from a browser   (default: *)
    RATE_<NAME>_PER_MIN / RATE_<NAME>_TOTAL_PER_MIN   rate limits per visitor / overall, NAME = UPLOAD, PREDICT,
                     SEARCH   (defaults: 10/20, 60/600, 120/1200; see src/serving/limits.py)

Request bodies over 64 KB (6 MB for /extract-skills) are refused before they are read.

Endpoints:
    GET  /health       liveness + which model is loaded + which features are on (Docker HEALTHCHECK, Render, CD)
    GET  /model        the bundle's metadata (registry version, MLflow run, ...)
    GET  /skills?q=    autocomplete for the skill search box
    GET  /roles        every role the model can recommend, with its family
    POST /predict      skills + experience → top-k roles, readiness, skill gap, learning path
    POST /extract-skills   resume file (PDF/DOCX, ≤ 5 MB) → skills in the model's spelling (src/serving/resume.py)
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from src.models.drift import observation
from src.serving import resume
from src.serving.consent import configure_consent_store
from src.serving.limits import BodySizeLimit, RateLimiter, has_valid_monitoring_token, rate_limited
from src.serving.monitoring import Monitor, PredictionTelemetry, configure_monitor, require_monitor
from src.serving.recommender import Recommender
from src.serving.schemas import MAX_SKILLS, ModelInfo, PredictRequest, PredictResponse, ResumeSkills, SkillSearch
from src.utils import ROOT, get_logger

log = get_logger("api")

MIN_SKILLS = int(os.environ.get("MIN_SKILLS", "5"))
LOW_CONFIDENCE = float(os.environ.get("LOW_CONFIDENCE", "0.2"))
MAX_RESUME_BYTES = resume.MAX_BYTES
RESUME_TYPES = {".pdf", ".docx"}
MAX_BODY_BYTES = 64_000  # JSON requests are tiny; only the resume upload needs more
RATE_LIMITS = {
    "upload": (10, 20),
    "predict": (60, 600),
    "search": (120, 1200),
    "auth": (20, 100),
}  # per visitor, total; per minute
_DOCS_PATHS = {"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json"}
_NO_STORE_PATHS = {"/predict", "/extract-skills", "/drift", "/drift/reset", "/metrics", "/model", "/roles"}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class SecurityHeadersMiddleware:
    """Block disabled schema/docs routes and apply defensive HTTP response headers."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        req_headers = dict(scope.get("headers", ()))
        is_https = scope.get("scheme") == "https" or req_headers.get(b"x-forwarded-proto") == b"https"

        extra_headers: list[tuple[bytes, bytes]] = [
            (b"x-content-type-options", b"nosniff"),
            (b"x-frame-options", b"DENY"),
            (b"referrer-policy", b"no-referrer"),
            (b"permissions-policy", b"geolocation=(), microphone=(), camera=()"),
            (b"x-permitted-cross-domain-policies", b"none"),
        ]
        if path in _NO_STORE_PATHS:
            extra_headers.append((b"cache-control", b"no-store"))
        if is_https:
            extra_headers.append((b"strict-transport-security", b"max-age=31536000; includeSubDomains"))

        if path in _DOCS_PATHS and method in {"GET", "HEAD"} and not _env_flag("PUBLIC_DOCS_ENABLED", True):
            body = b'{"detail":"Not Found"}'
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *extra_headers,
            ]
            await send({"type": "http.response.start", "status": 404, "headers": headers})
            await send({"type": "http.response.body", "body": b"" if method == "HEAD" else body})
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                present = {name.lower() for name, _ in headers}
                headers.extend((k, v) for k, v in extra_headers if k not in present)
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _limiter(name: str, per_client: int, total: int) -> RateLimiter:
    env = f"RATE_{name.upper()}"
    return RateLimiter(
        int(os.environ.get(f"{env}_PER_MIN", per_client)), int(os.environ.get(f"{env}_TOTAL_PER_MIN", total))
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = Path(os.environ.get("BUNDLE_DIR", ROOT / "bundle"))
    app.state.rec = Recommender(bundle)
    # The resume extractor's index is built once here, from the bundle's own vocabulary + keyness lookup,
    # so it always matches the model being served.
    app.state.extractor = resume.get_extractor(
        vocab_path=str(bundle / "skill_vocab.json"), keyness_path=str(bundle / "skill_keyness.json")
    )
    app.state.limits = {name: _limiter(name, *caps) for name, caps in RATE_LIMITS.items()}
    app.state.monitoring_token, app.state.monitor = configure_monitor(bundle, app.state.rec, MIN_SKILLS)
    app.state.consent_store = configure_consent_store()
    log.info("loaded %s", json.dumps(app.state.rec.meta))
    yield


app = FastAPI(
    title="Career Guidance API",
    description="Skills + experience → top job roles in India, with skill gap and learning path.",
    version="0.2.0",
    lifespan=lifespan,
)
# Added first so SecurityHeaders and CORS (added last) wrap errors like 413 cleanly.
app.add_middleware(BodySizeLimit, default=MAX_BODY_BYTES, per_path={"/extract-skills": MAX_RESUME_BYTES + 1_000_000})
app.add_middleware(PredictionTelemetry)
app.add_middleware(SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    # stripped: a space or line break pasted into the dashboard would otherwise never match the browser's Origin
    allow_origins=[
        o.strip()
        for o in os.environ.get("CORS_ORIGINS", "http://localhost:8080,http://127.0.0.1:8080").split(",")
        if o.strip()
    ],
    allow_methods=["GET", "POST"],  # the browser frontend lives on another domain (Render static site)
    allow_headers=["Content-Type", "Authorization"],
)


def rec(request: Request) -> Recommender:
    return request.app.state.rec


@app.get("/", include_in_schema=False)
def root():
    if _env_flag("PUBLIC_DOCS_ENABLED", True):
        return RedirectResponse("/docs")
    return {"service": "career-guidance-api", "status": "ok"}


@app.get("/health")
def health(request: Request):
    m = rec(request).meta
    return {
        "status": "ok",
        "model": m["model_name"],
        "version": str(m["version"]),
        "algorithm": m.get("algorithm"),
        "revision": os.environ.get("GIT_SHA", "dev"),  # git commit the image was built from
        "features": {"resume_upload": True, "course_links": bool(rec(request).courses)},
    }


@app.get("/metrics", include_in_schema=False)
def metrics(monitor: Annotated[Monitor, Depends(require_monitor)]):
    text = monitor.metrics()
    evidence_dir = os.environ.get("PHASE3_EVIDENCE_DIR")
    if evidence_dir:
        from src.serving.phase3_evidence import evidence_metrics

        text += evidence_metrics(Path(evidence_dir))
    return PlainTextResponse(text, media_type="text/plain; version=0.0.4")


@app.get("/drift", include_in_schema=False)
def drift(monitor: Annotated[Monitor, Depends(require_monitor)]):
    return monitor.report()


@app.post("/drift/reset", include_in_schema=False)
def reset_drift(
    monitor: Annotated[Monitor, Depends(require_monitor)],
    window: Literal["live", "real_2025_demo", "synthetic_2026_demo"] = "live",
):
    if os.environ.get("PHASE3_DEMO", "").lower() != "true":
        raise HTTPException(404)
    return monitor.reset(window)


def _require_public_metadata(request: Request) -> None:
    if not _env_flag("PUBLIC_METADATA_ENABLED", True) and not has_valid_monitoring_token(request):
        raise HTTPException(404)


@app.get("/model", dependencies=[Depends(_require_public_metadata), Depends(rate_limited("search"))])
def model(request: Request):
    return rec(request).meta


@app.get("/skills", response_model=SkillSearch, dependencies=[Depends(rate_limited("search"))])
def skills(request: Request, q: str = Query("", max_length=60), limit: int = Query(10, ge=1, le=50)):
    return SkillSearch(query=q, matches=rec(request).search(q, limit))


@app.get("/roles", dependencies=[Depends(_require_public_metadata), Depends(rate_limited("search"))])
def roles(request: Request):
    r = rec(request)
    return [{"role": str(c), "family": r.roles.get(str(c), {}).get("family")} for c in r.model.classes_]


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(rate_limited("predict"))])
def predict(body: PredictRequest, request: Request):
    t = time.perf_counter()
    r = rec(request)
    cleaned = r.clean(body.skills)
    sample = None
    if request.app.state.monitor is not None:
        sample = observation(cleaned.known, cleaned.unknown, body.experience_years, r.vocab)
        request.state.phase3_observation = sample
    if len(cleaned.known) < MIN_SKILLS:
        raise HTTPException(
            status_code=422,
            detail={
                "message": f"need at least {MIN_SKILLS} skills the model knows, got {len(cleaned.known)}",
                "skills_used": cleaned.known,
                "unknown_skills": cleaned.unknown,
                "suggestions": {u: r.search(u, 3) for u in cleaned.unknown},
            },
        )
    recs = r.recommend(cleaned.known, body.experience_years, body.top_k)
    m = r.meta
    consent_store = getattr(request.app.state, "consent_store", None)
    if body.consent_for_training and consent_store is not None:
        consent_store.record(
            known_skills=cleaned.known,
            experience_years=body.experience_years,
            top_role=recs[0]["role"],
            confidence=recs[0]["confidence"],
            model_version=str(m["version"]),
        )
    response = PredictResponse(
        model=ModelInfo(model_name=m["model_name"], version=str(m["version"]), algorithm=m.get("algorithm")),
        skills_used=cleaned.known,
        unknown_skills=cleaned.unknown,
        low_confidence=recs[0]["confidence"] < LOW_CONFIDENCE,
        recommendations=recs,
        consent_recorded=body.consent_for_training,
    )
    if sample is not None:
        request.state.phase3_observation = replace(sample, role=recs[0]["role"], confidence=recs[0]["confidence"])
    # One JSON line per prediction (counts and the predicted role only, no skills or resume text).
    # Written whether or not the in-memory drift monitor is on, so container logs keep the audit trail.
    log.info(
        "prediction %s",
        json.dumps(
            {
                "model_version": m["version"],
                "n_skills": len(cleaned.known),
                "n_unknown": len(cleaned.unknown),
                "top_role": recs[0]["role"],
                "confidence": recs[0]["confidence"],
                "latency_ms": round((time.perf_counter() - t) * 1000, 2),
            }
        ),
    )
    return response


@app.post("/extract-skills", response_model=ResumeSkills, dependencies=[Depends(rate_limited("upload"))])
async def extract_skills(request: Request, file: Annotated[UploadFile, File()]):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in RESUME_TYPES:
        raise HTTPException(415, "Please upload a PDF or a .docx file.")
    data = await file.read(MAX_RESUME_BYTES + 1)  # never read more than the limit into memory
    if len(data) > MAX_RESUME_BYTES:
        raise HTTPException(413, f"The file is too large (limit {MAX_RESUME_BYTES // 1_000_000} MB).")
    try:
        # Parsing is CPU work: run it in a worker thread so the server keeps answering other requests.
        result = await run_in_threadpool(
            resume.extract_skills, data, file.filename, MAX_SKILLS, request.app.state.extractor
        )
    except resume.ResumeError as e:  # corrupt, encrypted, wrong content: the message is safe to show
        raise HTTPException(422, str(e)) from None
    vocab = rec(request).vocab
    skills = [s for s in result.names if s in vocab]
    message = result.message
    if not skills and not message:
        message = "We could not find skills from our list in this resume. You can add them manually."
    # Never log resume content (personal data): counts only.
    log.info("resume %s", json.dumps({"type": suffix, "bytes": len(data), "code": result.code, "skills": len(skills)}))
    return ResumeSkills(
        skills=skills,
        from_skills_section=[s.skill for s in result.skills if s.in_skills_section and s.skill in vocab],
        ignored=len(result.names) - len(skills),
        message=message,
        warnings=result.warnings,
    )
