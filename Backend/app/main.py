"""
main.py — FastAPI application entry point
==========================================
Registers the SentenceTransformer embed function at startup so all
agents can call db.qdrant._embed() without circular imports.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-28s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Single source of truth for the PDF output directory.
# drafting.py reads PDF_OUTPUT_DIR too — they MUST resolve to the same path.
# Default is a local "files" folder next to main.py (works in dev and Docker).
# ---------------------------------------------------------------------------
PDF_DIR = Path(os.getenv("PDF_OUTPUT_DIR", "files")).resolve()
PDF_DIR.mkdir(parents=True, exist_ok=True)
logger.info("[Config] PDF output directory: %s", PDF_DIR)


# ---------------------------------------------------------------------------
# Lifespan: load heavy models once at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[Startup] Loading SentenceTransformer model…")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(
        os.getenv("EMBED_MODEL_NAME", "nomic-ai/nomic-embed-text-v1.5"),
        trust_remote_code=True,
    )
    logger.info(
        "[Startup] Model loaded. Embedding dim: %d",
        model.get_sentence_embedding_dimension(),
    )

    def embed_fn(text: str) -> list[float]:
        return model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    # Register with qdrant client
    from app.db import qdrant as qdrant_module
    qdrant_module.set_embed_fn(embed_fn)

    # Verify Qdrant connectivity
    try:
        client = qdrant_module.get_qdrant_client()
        collections = await client.get_collections()
        names = [c.name for c in collections.collections]
        logger.info("[Startup] Qdrant connected. Collections: %s", names)
    except Exception as exc:
        logger.error("[Startup] Qdrant connection failed: %s", exc)

    yield
    logger.info("[Shutdown] Cleaning up…")


# ---------------------------------------------------------------------------
# App — created ONCE. Lifespan, mounts, middleware, and routers all go here.
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Vaakil — Indian Labour Law AI",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve generated PDFs at /files/<filename>
# PDF_DIR above must match the directory drafting.py writes to.
app.mount("/files", StaticFiles(directory=str(PDF_DIR)), name="files")

# Register routers
from app.api.chat_router import router as chat_router
from app.api.user_router import router as user_router

app.include_router(chat_router)
app.include_router(user_router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "vaakil-backend"}