"""FastAPI application factory and server startup configuration."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from faq_validator.api.routes import get_validator, router
from faq_validator.core.config import settings
from faq_validator.core.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager initializing models on startup."""
    logger.info("Initializing FAQ Validation Engine on application startup...")
    # Preload models into memory
    validator = get_validator()
    for name, model in validator.models.items():
        try:
            logger.info(f"Preloading model '{name}'...")
            model.load_model()
        except Exception as e:
            logger.warning(f"Lazy-loading will be used for '{name}'. Reason: {e}")
    logger.info("FAQ Validation Engine successfully warmed up.")
    yield
    logger.info("Shutting down FAQ Validation API service.")


def create_app() -> FastAPI:
    """Creates and configures the FastAPI application instance."""
    app = FastAPI(
        title=settings.api.title,
        version=settings.api.version,
        description=settings.api.description,
        lifespan=lifespan,
    )

    # Enable CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register API routers
    app.include_router(router)

    return app


app = create_app()
