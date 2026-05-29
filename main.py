"""
AI Support Copilot — FastAPI Application
=========================================
Main entrypoint. Registers all routes, middleware, and lifespan events.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import chat, debug, docs_search, health
from src.api.auth import APIKeyMiddleware
from src.rag.retriever import Retriever
from src.api.state import AppState


# ── Lifespan: warm up heavy resources once at startup ─────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model and vector store before serving requests."""
    print("🚀  Starting AI Support Copilot...")

    state = AppState()
    await state.initialize()
    app.state.app = state

    print("✅  Ready — model loaded, vector store connected.")
    yield

    print("🛑  Shutting down...")
    await state.teardown()


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="AI Support Copilot",
        description=(
            "Fine-tuned Llama 3 + RAG for developer debugging. "
            "Answers Python errors, FastAPI issues, ML bugs, and more."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # tighten in production
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── API Key auth (skip /health) ───────────────────────────────────────────
    app.add_middleware(APIKeyMiddleware)

    # ── Request timing ────────────────────────────────────────────────────────
    @app.middleware("http")
    async def add_timing_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        response.headers["X-Process-Time"] = f"{elapsed:.4f}s"
        return response

    # ── Global error handler ─────────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "type": type(exc).__name__},
        )

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(health.router, tags=["Health"])
    app.include_router(chat.router,   prefix="/v1", tags=["Chat"])
    app.include_router(debug.router,  prefix="/v1", tags=["Debug"])
    app.include_router(docs_search.router, prefix="/v1", tags=["Docs"])

    return app


app = create_app()
