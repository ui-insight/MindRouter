############################################################
#
# mindrouter - LLM Inference Translator and Load Balancer
#
# __init__.py: API endpoints package and router configuration
#
# Luke Sheneman
# Research Computing and Data Services (RCDS)
# Institute for Interdisciplinary Data Sciences (IIDS)
# University of Idaho
# sheneman@uidaho.edu
#
############################################################

"""API endpoints for MindRouter."""

from fastapi import APIRouter

from backend.app.api.v1_openai import router as openai_router
from backend.app.api.ollama_api import router as ollama_router
from backend.app.api.anthropic_api import router as anthropic_router
from backend.app.api.responses_api import router as responses_router
from backend.app.api.conversations_api import router as conversations_router
from backend.app.api.admin_api import router as admin_router
from backend.app.api.models_api import router as models_router
from backend.app.api.health import router as health_router
from backend.app.api.telemetry_api import router as telemetry_router
from backend.app.api.search_api import router as search_router
from backend.app.api.voice_api import router as voice_router
from backend.app.api.video_api import router as video_router
from backend.app.api.mesh_api import router as mesh_router
from backend.app.api.apps_api import router as apps_router
from backend.app.api.me_api import router as me_router
from backend.app.api.decisions_api import router as decisions_router
from backend.app.api.extract_api import router as extract_router
from backend.app.api.device_linking import router as device_linking_router

# Create main API router
api_router = APIRouter()

# Include all sub-routers
api_router.include_router(health_router)
api_router.include_router(openai_router)
api_router.include_router(ollama_router)
api_router.include_router(anthropic_router)
api_router.include_router(responses_router)
api_router.include_router(conversations_router)
api_router.include_router(models_router)
api_router.include_router(admin_router, prefix="/api/admin", tags=["admin"])
api_router.include_router(telemetry_router, prefix="/api/admin/telemetry", tags=["telemetry"])
api_router.include_router(search_router)
api_router.include_router(voice_router)
api_router.include_router(video_router)
api_router.include_router(mesh_router)
api_router.include_router(apps_router)
api_router.include_router(me_router)
api_router.include_router(decisions_router)
api_router.include_router(extract_router)
api_router.include_router(device_linking_router)

__all__ = ["api_router"]
