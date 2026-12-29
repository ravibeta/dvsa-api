"""
Base settings for DVSA API project.
This file contains common settings for all environments.
"""

import os
from pathlib import Path
from datetime import timedelta

# Build paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
APPS_DIR = BASE_DIR / "apps"

# Security
SECRET_KEY = os.environ.get("SECRET_KEY", "django-insecure-development-key")
DEBUG = os.environ.get("DEBUG", "False") == "True"
ALLOWED_HOSTS = os.environ.get("ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")

# Application definition
DJANGO_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
]

THIRD_PARTY_APPS = [
    "rest_framework",
    "rest_framework.authtoken",
    "corsheaders",
    "django_filters",
    "drf_spectacular",
    "django_extensions",
    "channels",
]

LOCAL_APPS = [
    "apps.users.apps.UsersConfig",
    "apps.videos.apps.VideosConfig",
    "apps.analytics.apps.AnalyticsConfig",
    "apps.storage.apps.StorageConfig",
    "apps.observability.apps.ObservabilityConfig",
    "apps.media.apps.MediaConfig",
    "apps.jobs.apps.JobsConfig",
    "apps.notifications.apps.NotificationsConfig",
]

INSTALLED_APPS = DJANGO_APPS + THIRD_PARTY_APPS + LOCAL_APPS

# Custom user model (email-based auth — see apps/users/models.py).
AUTH_USER_MODEL = "users.User"

# Middleware
MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

# Database
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

# Password validation
AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
        "OPTIONS": {"min_length": 10},
    },
    {
        "NAME": "django.contrib.auth.password_validation.CommonPasswordValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.NumericPasswordValidator",
    },
]

# Internationalization
LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

# Static files
STATIC_URL = "/static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
STATICFILES_DIRS = [BASE_DIR / "static"]

# Media files
MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

# Default primary key field type
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# REST Framework Configuration
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": [
        "rest_framework_simplejwt.authentication.JWTAuthentication",
        "rest_framework.authentication.TokenAuthentication",
    ],
    "DEFAULT_PERMISSION_CLASSES": [
        "rest_framework.permissions.IsAuthenticated",
    ],
    "DEFAULT_PAGINATION_CLASS": "core.pagination.StandardResultsSetPagination",
    "PAGE_SIZE": int(os.environ.get("API_PAGINATION_SIZE", 50)),
    "DEFAULT_FILTER_BACKENDS": [
        "django_filters.rest_framework.DjangoFilterBackend",
        "rest_framework.filters.SearchFilter",
        "rest_framework.filters.OrderingFilter",
    ],
    "DEFAULT_SCHEMA_CLASS": "drf_spectacular.openapi.AutoSchema",
    "DEFAULT_THROTTLE_CLASSES": [
        "rest_framework.throttling.AnonRateThrottle",
        "rest_framework.throttling.UserRateThrottle",
    ],
    "DEFAULT_THROTTLE_RATES": {
        "anon": "100/hour",
        "user": "1000/hour",
        "video-upload": "20/hour",
    },
    "EXCEPTION_HANDLER": "core.exceptions.exception_handler",
}

# ---------------------------------------------------------------------------
# Video upload hardening
# ---------------------------------------------------------------------------
# In-memory buffering caps (defense in depth). The hard per-upload ceiling is
# enforced in VideoUploadAPIView (MAX_UPLOAD_BYTES = 500 MB); these only bound
# how much Django holds in RAM. Any upload larger than FILE_UPLOAD_MAX_MEMORY_SIZE
# is spooled to a temp file, which the view then streams via ``.chunks()``.
FILE_UPLOAD_MAX_MEMORY_SIZE = int(
    os.environ.get("FILE_UPLOAD_MAX_MEMORY_SIZE", 5 * 1024 * 1024)
)  # 5 MB
# Bounds the non-file portion of a request body (multipart file parts are
# exempt from this check, so it never limits the uploaded video itself).
DATA_UPLOAD_MAX_MEMORY_SIZE = int(
    os.environ.get("DATA_UPLOAD_MAX_MEMORY_SIZE", 5 * 1024 * 1024)
)  # 5 MB

# Fabricated-footage screen (core.azure.synth_screen). Set the env var to a
# falsey value ("0"/"false"/"no") to skip screening entirely on the upload
# path; uploads then bypass the synth screen and proceed straight to storage.
VIDEO_SYNTH_SCREEN_ENABLED = os.environ.get(
    "VIDEO_SYNTH_SCREEN_ENABLED", "true"
).strip().lower() not in ("0", "false", "no", "")

# JWT Configuration
SIMPLE_JWT = {
    "ACCESS_TOKEN_LIFETIME": timedelta(
        hours=int(os.environ.get("JWT_EXPIRATION_HOURS", 24))
    ),
    "REFRESH_TOKEN_LIFETIME": timedelta(days=7),
    "ROTATE_REFRESH_TOKENS": True,
    "BLACKLIST_AFTER_ROTATION": True,
    "ALGORITHM": os.environ.get("JWT_ALGORITHM", "HS256"),
    "SIGNING_KEY": os.environ.get("JWT_SECRET_KEY", SECRET_KEY),
    "AUTH_HEADER_TYPES": ("Bearer",),
}

# CORS Configuration
CORS_ALLOWED_ORIGINS = os.environ.get(
    "CORS_ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:8000"
).split(",")

CORS_ALLOW_CREDENTIALS = True

# =========================================================================
# Azure configuration contract
# -------------------------------------------------------------------------
# Single source of truth for the session-scoped Azure environment provisioned
# by ``core.azure`` (see core/azure/README.md). Everything is env-driven so the
# same code runs locally (dry-run), in CI, and against a real subscription.
# =========================================================================

# Control-plane (ARM) credentials & placement — needed only to *provision*
# global resources. When absent, core.azure falls back to dry-run mode.
AZURE_SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID")
AZURE_RESOURCE_GROUP = os.environ.get("AZURE_RESOURCE_GROUP", "rg-dvsa")
AZURE_LOCATION = os.environ.get("AZURE_LOCATION", "eastus")
# Provisioning backend: "auto" (real if creds present else dry-run) | "sdk" |
# "terraform" | "dryrun".
AZURE_PROVISIONER = os.environ.get("AZURE_PROVISIONER", "auto")

# Azure Blob Storage (data lake for aerial frames + derived artifacts)
AZURE_ACCOUNT_NAME = os.environ.get("AZURE_ACCOUNT_NAME")
AZURE_ACCOUNT_KEY = os.environ.get("AZURE_ACCOUNT_KEY")
AZURE_CONTAINER_NAME = os.environ.get("AZURE_CONTAINER_NAME", "videos")
# Dedicated drone-video account required by the session environment.
AZURE_STORAGE_ACCOUNT = os.environ.get("AZURE_STORAGE_ACCOUNT", "sadronevideo")
AZURE_STORAGE_CONNECTION_STRING = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
AZURE_STORAGE_INPUT_CONTAINER = os.environ.get("AZURE_STORAGE_INPUT_CONTAINER", "input")
AZURE_STORAGE_OUTPUT_CONTAINER = os.environ.get(
    "AZURE_STORAGE_OUTPUT_CONTAINER", "output"
)

# Azure AI Vision
AZURE_AI_VISION_API_KEY = os.environ.get("AZURE_AI_VISION_API_KEY")
AZURE_AI_VISION_REGION = os.environ.get("AZURE_AI_VISION_REGION", "eastus")
AZURE_AI_VISION_ENDPOINT = os.environ.get("AZURE_AI_VISION_ENDPOINT")

# Azure AI Search
AZURE_SEARCH_SERVICE_NAME = os.environ.get("AZURE_SEARCH_SERVICE_NAME")
AZURE_SEARCH_ENDPOINT = os.environ.get(
    "AZURE_SEARCH_ENDPOINT",
    (f"https://{AZURE_SEARCH_SERVICE_NAME}.search.windows.net"
     if AZURE_SEARCH_SERVICE_NAME else None),
)
AZURE_SEARCH_ADMIN_KEY = os.environ.get("AZURE_SEARCH_ADMIN_KEY")
AZURE_SEARCH_INDEX_NAME = os.environ.get("AZURE_SEARCH_INDEX_NAME", "dvsa-index")
AZURE_SEARCH_SKU = os.environ.get("AZURE_SEARCH_SKU", "standard")
# Embedding width stored per aerial frame (text-embedding-ada-002 == 1536).
AZURE_SEARCH_VECTOR_DIMENSIONS = int(
    os.environ.get("AZURE_SEARCH_VECTOR_DIMENSIONS", 1536)
)

# Azure OpenAI / AI Foundry (models, agents, deployments)
AZURE_OPENAI_ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ACCOUNT = os.environ.get("AZURE_OPENAI_ACCOUNT", "dvsa-foundry")
AZURE_OPENAI_GPT_DEPLOYMENT = os.environ.get("AZURE_OPENAI_GPT_DEPLOYMENT", "gpt-4o-mini")
AZURE_OPENAI_GPT_MODEL = os.environ.get("AZURE_OPENAI_GPT_MODEL", "gpt-4o-mini")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = os.environ.get(
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-ada-002"
)
AZURE_OPENAI_EMBEDDING_MODEL = os.environ.get(
    "AZURE_OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002"
)

# Per-session isolation strategy: "index" (one search index per session) |
# "filter" (shared index, rows tagged + filtered by session/user).
AZURE_SESSION_ISOLATION = os.environ.get("AZURE_SESSION_ISOLATION", "index")
# Path to the Terraform module used by the "terraform" provisioner.
AZURE_TERRAFORM_DIR = os.environ.get(
    "AZURE_TERRAFORM_DIR", str(BASE_DIR / "solution-accelerator")
)

# --- Runtime data-plane (ported from ezvision my_droneworld_api) ----------
# API versions for the Vision / Search / embedding model REST calls.
AZURE_VISION_API_VERSION = os.environ.get("AZURE_VISION_API_VERSION", "2024-02-01")
AZURE_SEARCH_API_VERSION = os.environ.get(
    "AZURE_SEARCH_API_VERSION", "2025-08-01-preview"
)
AZURE_VISION_MODEL_VERSION = os.environ.get("AZURE_VISION_MODEL_VERSION", "2023-04-15")

# Azure AI Foundry project (agents/threads live here).
AZURE_PROJECT_ENDPOINT = os.environ.get("AZURE_PROJECT_ENDPOINT")
AZURE_PROJECT_API_KEY = os.environ.get("AZURE_PROJECT_API_KEY")
AZURE_AGENT_MODEL = os.environ.get("AZURE_AGENT_MODEL", "gpt-4o-mini")
AZURE_EMBEDDING_MODEL = os.environ.get("AZURE_EMBEDDING_MODEL", "text-embedding-ada-002")
# AI Search resource coordinates used by the agentic retrieval pipeline.
AZURE_SEARCH_CONNECTION_ID = os.environ.get("AZURE_SEARCH_CONNECTION_ID")
AZURE_SEARCH_RESOURCE_ID = os.environ.get("AZURE_SEARCH_RESOURCE_ID")
AZURE_SEARCH_SUBSCRIPTION = os.environ.get("AZURE_SEARCH_SUBSCRIPTION")
AZURE_SEARCH_RESOURCE_GROUP = os.environ.get("AZURE_SEARCH_RESOURCE_GROUP")
AZURE_SEARCH_LOCATION = os.environ.get("AZURE_SEARCH_LOCATION", "eastus")
# Foundry agent role names.
AZURE_FN_AGENT_NAME = os.environ.get("AZURE_FN_AGENT_NAME", "fn-agent-in-a-team")
AZURE_CHAT_AGENT_NAME = os.environ.get("AZURE_CHAT_AGENT_NAME", "chat-agent-in-a-team")
AZURE_SEARCH_AGENT_NAME = os.environ.get(
    "AZURE_SEARCH_AGENT_NAME", "search-agent-in-a-team"
)
AZURE_TOOL_AGENT_NAME = os.environ.get("AZURE_TOOL_AGENT_NAME", "tool-agent-in-a-team")

# Azure Video Indexer.
AZURE_VIDEO_INDEXER_URL = os.environ.get(
    "AZURE_VIDEO_INDEXER_URL", "https://api.videoindexer.ai"
)
AZURE_VIDEO_INDEXER_REGION = os.environ.get("AZURE_VIDEO_INDEXER_REGION", "eastus")
AZURE_VIDEO_INDEXER_ACCOUNT = os.environ.get("AZURE_VIDEO_INDEXER_ACCOUNT")
AZURE_VIDEO_INDEXER_API_KEY = os.environ.get("AZURE_VIDEO_INDEXER_API_KEY")
AZURE_VIDEO_INDEXER_ACCESS_TOKEN = os.environ.get("AZURE_VIDEO_INDEXER_ACCESS_TOKEN", "")

# Perplexity (image geolocation + multimodal retrieval fallback).
PERPLEXITY_CHAT_API_KEY = os.environ.get("PERPLEXITY_CHAT_API_KEY")
PERPLEXITY_CHAT_API_URL = os.environ.get(
    "PERPLEXITY_CHAT_API_URL", "https://api.perplexity.ai/chat/completions"
)
PERPLEXITY_GEO_API_KEY = os.environ.get("PERPLEXITY_GEO_API_KEY")
PERPLEXITY_GEO_API_URL = os.environ.get(
    "PERPLEXITY_GEO_API_URL", "https://api.perplexity.ai/v1/image/geolocation"
)

# Qwen VLM tool (Azure AI Foundry, OpenAI-compatible chat completions).
# Registered as a peer function-tool alongside Perplexity/AI-Search retrieval.
# DVSA_QWEN_ENABLED is the global on/off: on by default; set it falsy to keep the
# agent tool set exactly as it was before Qwen (backward compatible).
DVSA_QWEN_ENABLED = os.environ.get("DVSA_QWEN_ENABLED", "true")
DVSA_QWEN_API_KEY = os.environ.get("DVSA_QWEN_API_KEY")
DVSA_QWEN_ENDPOINT = os.environ.get(
    "DVSA_QWEN_ENDPOINT",
    "https://found-vision-1.services.ai.azure.com/openai/v1/chat/completions",
)
DVSA_QWEN_MODEL = os.environ.get("DVSA_QWEN_MODEL", "qwen--qwen3.5-0.8b")
# Backend for the Qwen tool: "azure" (default) calls the Foundry endpoint above;
# "onnx" runs Qwen3.5-0.8B locally via onnxruntime-genai for standalone, Azure-free
# deployments, loading the model from DVSA_QWEN_ONNX_MODEL_PATH.
DVSA_QWEN_BACKEND = os.environ.get("DVSA_QWEN_BACKEND", "azure")
DVSA_QWEN_ONNX_MODEL_PATH = os.environ.get("DVSA_QWEN_ONNX_MODEL_PATH", "")

# Local Ollama baseline for the /baseline-test endpoint: runs qwen2.5vl:7b via a
# local Ollama server and returns only its raw answer, so it can be compared
# directly against the regular agentic chat endpoint. No Azure involved.
DVSA_OLLAMA_HOST = os.environ.get("DVSA_OLLAMA_HOST", "http://localhost:8848")
DVSA_OLLAMA_QWEN_MODEL = os.environ.get("DVSA_OLLAMA_QWEN_MODEL", "qwen2.5vl:7b")
# Chat second pass (core/azure/chat_refine.py): when that Ollama model is up, it rewrites
# each chat answer to address the question, looking at the answer's 3D-map image and the
# video's orthomosaic. Any failure or timeout keeps the original answer.
DVSA_CHAT_QWEN_REFINE = os.environ.get("DVSA_CHAT_QWEN_REFINE", "true")
DVSA_CHAT_QWEN_TIMEOUT_S = os.environ.get("DVSA_CHAT_QWEN_TIMEOUT_S", "45")
DVSA_CHAT_QWEN_NUM_PREDICT = os.environ.get("DVSA_CHAT_QWEN_NUM_PREDICT", "512")
DVSA_CHAT_QWEN_IMAGE_MAX_SIDE = os.environ.get("DVSA_CHAT_QWEN_IMAGE_MAX_SIDE", "1024")
# Vehicle questions also get a summary of the video's vehicles_tracking.json (POST /videos/vehicles/).
DVSA_CHAT_TRACKING = os.environ.get("DVSA_CHAT_TRACKING", "true")
DVSA_CHAT_TRACKING_MAX_CHARS = os.environ.get("DVSA_CHAT_TRACKING_MAX_CHARS", "3000")
# Prompt-injection safeguards for chat and baseline-test (core/azure/chat_guard.py): question
# cleaning and length limit, StackOne Defender on the question (QUERY threshold) and on
# retrieved text / tool results / the draft (DATA threshold), tool arguments pinned to the
# request's account, and links/markup/secrets removed from answers.
DVSA_CHAT_GUARD = os.environ.get("DVSA_CHAT_GUARD", "true")
DVSA_CHAT_GUARD_DEFENDER = os.environ.get("DVSA_CHAT_GUARD_DEFENDER", "true")
DVSA_CHAT_MAX_QUERY_CHARS = os.environ.get("DVSA_CHAT_MAX_QUERY_CHARS", "500")
DVSA_CHAT_GUARD_QUERY_THRESHOLD = os.environ.get("DVSA_CHAT_GUARD_QUERY_THRESHOLD", "0.9")
DVSA_CHAT_GUARD_DATA_THRESHOLD = os.environ.get("DVSA_CHAT_GUARD_DATA_THRESHOLD", "0.52")
# Local stand-in for Azure search in chat when it is unreachable (core/local_rag): keyframes
# captioned by the local vision model, embedded with a Hugging Face Hub model on CPU, stored in
# pgvector (docker-compose.vggt.yml) and narrated by the local chat model. Off without a URL.
DVSA_LOCAL_RAG = os.environ.get("DVSA_LOCAL_RAG", "true")
DVSA_PGVECTOR_URL = os.environ.get("DVSA_PGVECTOR_URL", "")
DVSA_LOCAL_RAG_CHAT_MODEL = os.environ.get("DVSA_LOCAL_RAG_CHAT_MODEL", "qwen2.5:7b-instruct")
DVSA_LOCAL_RAG_CAPTION_MODEL = os.environ.get("DVSA_LOCAL_RAG_CAPTION_MODEL", "qwen2.5vl:7b")
DVSA_LOCAL_RAG_EMBED_MODEL = os.environ.get("DVSA_LOCAL_RAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
DVSA_LOCAL_RAG_TOP_K = os.environ.get("DVSA_LOCAL_RAG_TOP_K", "6")
DVSA_LOCAL_RAG_MIN_SCORE = os.environ.get("DVSA_LOCAL_RAG_MIN_SCORE", "0.5")
DVSA_LOCAL_RAG_ANSWER_TIMEOUT_S = os.environ.get("DVSA_LOCAL_RAG_ANSWER_TIMEOUT_S", "45")
# Counting questions: the top keyframes the captions point to are also shown to the vision model.
DVSA_LOCAL_RAG_LOOK_FRAMES = os.environ.get("DVSA_LOCAL_RAG_LOOK_FRAMES", "3")
DVSA_LOCAL_RAG_LOOK_MAX_SIDE = os.environ.get("DVSA_LOCAL_RAG_LOOK_MAX_SIDE", "1024")
DVSA_LOCAL_RAG_LOOK_TIMEOUT_S = os.environ.get("DVSA_LOCAL_RAG_LOOK_TIMEOUT_S", "40")

# Sample object/scene image URIs used by object-in-scene search.
SAMPLE_OBJECT_URI = os.environ.get("SAMPLE_OBJECT_URI", "")
SAMPLE_SCENE_URI = os.environ.get("SAMPLE_SCENE_URI", "")

# Celery Configuration
CELERY_BROKER_URL = os.environ.get("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.environ.get("CELERY_RESULT_BACKEND", "redis://localhost:6379/0")
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_TIMEZONE = "UTC"

# Logging Configuration
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "verbose": {
            "format": "[{levelname}] {asctime} {module} {process:d} {thread:d} {message}",
            "style": "{",
        },
        "simple": {
            "format": "[{levelname}] {asctime} {module} {message}",
            "style": "{",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "simple",
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": BASE_DIR / "logs" / "dvsa.log",
            "maxBytes": 1024 * 1024 * 10,  # 10MB
            "backupCount": 10,
            "formatter": "verbose",
        },
    },
    "loggers": {
        "django": {
            "handlers": ["console", "file"],
            "level": os.environ.get("LOG_LEVEL", "INFO"),
            "propagate": False,
        },
        "apps": {
            "handlers": ["console", "file"],
            "level": "DEBUG",
            "propagate": False,
        },
    },
}

# Create logs directory
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# API Configuration
API_TIMEOUT_SECONDS = int(os.environ.get("API_TIMEOUT_SECONDS", 30))
MAX_VIDEO_UPLOAD_SIZE = int(os.environ.get("MAX_VIDEO_UPLOAD_SIZE", 1073741824))  # 1GB
ALLOWED_VIDEO_FORMATS = os.environ.get("ALLOWED_VIDEO_FORMATS", "mp4,avi,mov,mkv").split(",")

# Geospatial Configuration
GEOSPATIAL_ENABLED = os.environ.get("GEOSPATIAL_ENABLED", "True") == "True"
GPS_PRECISION_METERS = int(os.environ.get("GPS_PRECISION_METERS", 5))

# Commentary-driven Observability Layer
# Parallel telemetry layer that turns vision-routine output into wide,
# query-time-aggregatable commentary events. Disabled by default so existing
# vision runs are unaffected until explicitly switched on.
COMMENTARY_ENABLED = os.environ.get("COMMENTARY_ENABLED", "False") == "True"
# Sink for routine-generated commentary: "null" | "db" | "memory" | "otel".
# Comma-separated values fan out to all (e.g. "db,otel").
COMMENTARY_SINK = os.environ.get("COMMENTARY_SINK", "db")
# Commentary generator: "template" (deterministic, no LLM) | "vlm" (model-backed).
COMMENTARY_COMMENTATOR = os.environ.get("COMMENTARY_COMMENTATOR", "template")
# LLM backend for the "vlm" commentator and the semantic agent (Phase 4):
# "echo" (deterministic, offline) | "azure" (Azure OpenAI via AZURE_OPENAI_*).
COMMENTARY_LLM = os.environ.get("COMMENTARY_LLM", "echo")
AZURE_OPENAI_API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-06-01")

# MELT / OpenTelemetry export (Phase 3). Commentary -> Logs, derived metrics ->
# Metrics, routine spans -> Traces, shipped over OTLP/HTTP+JSON to any collector.
# Base endpoint (no signal suffix), e.g. "http://localhost:4318".
OTEL_EXPORTER_OTLP_ENDPOINT = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
OTEL_SERVICE_NAME = os.environ.get("OTEL_SERVICE_NAME", "dvsa-api")
COMMENTARY_OTEL_SIGNALS = os.environ.get("COMMENTARY_OTEL_SIGNALS", "logs,metrics,traces")

# Vehicle tracking video (`/videos/vehicles/`, apps/videos/vehicles.py, core/vehicles/). The detector
# needs the optional `ultralytics` + `torch` stack (requirements/vehicles.txt); without it the
# endpoint returns 503 and nothing else is affected. Ultralytics/YOLO weights are AGPL-3.0.
DVSA_VEHICLES_WEIGHTS = os.environ.get("DVSA_VEHICLES_WEIGHTS", "yolo26x.pt")
DVSA_VEHICLES_MODEL_DIR = os.environ.get("DVSA_VEHICLES_MODEL_DIR", str(BASE_DIR / "models"))
DVSA_VEHICLES_DEVICE = os.environ.get("DVSA_VEHICLES_DEVICE", "")          # "" = auto (cuda > mps > cpu)
DVSA_VEHICLES_IMGSZ = os.environ.get("DVSA_VEHICLES_IMGSZ", "0")         # 0 = auto (1.5x frame long side)
DVSA_VEHICLES_CONF = os.environ.get("DVSA_VEHICLES_CONF", "0.10")
DVSA_VEHICLES_TILE = os.environ.get("DVSA_VEHICLES_TILE", "false")
DVSA_VEHICLES_TARGET_FPS = os.environ.get("DVSA_VEHICLES_TARGET_FPS", "15")  # detection rate
DVSA_VEHICLES_MAX_SECONDS = os.environ.get("DVSA_VEHICLES_MAX_SECONDS", "600")  # cap per request
DVSA_VEHICLES_MOTION_MODEL = os.environ.get("DVSA_VEHICLES_MOTION_MODEL", "similarity")
DVSA_VEHICLES_MAX_RENDER_EDGE = os.environ.get("DVSA_VEHICLES_MAX_RENDER_EDGE", "1920")
DVSA_VEHICLES_MAX_JOBS = os.environ.get("DVSA_VEHICLES_MAX_JOBS", "1")      # concurrent runs
DVSA_VEHICLES_SAS_HOURS = os.environ.get("DVSA_VEHICLES_SAS_HOURS", "24")

# Object store (docs/object_store_plan.md): tracked objects as queryable rows.
# DVSA_OBJECTS_STORE: the one switch for the store. On: whole-video /vehicles runs and SORT analyses
#   write ObjectTrack/TrackPoint rows, the chat reads them, and /objects/ and /zones/ answer. Off: none
#   of that happens (the endpoints return 503); /vehicles, /vggt-slam and the chat work as before.
# DVSA_OBJECTS_GEOREF: place positions on the stored orthomosaic (needs storage access).
# DVSA_OBJECTS_MAX_SCAN: most tracks a path filter (areas, lines, turns) examines per request.
DVSA_OBJECTS_STORE = os.environ.get("DVSA_OBJECTS_STORE", "true")
DVSA_OBJECTS_GEOREF = os.environ.get("DVSA_OBJECTS_GEOREF", "true")
DVSA_OBJECTS_MAX_SCAN = os.environ.get("DVSA_OBJECTS_MAX_SCAN", "2000")
DVSA_FFMPEG = os.environ.get("DVSA_FFMPEG", "")    # explicit ffmpeg path (else PATH, else imageio-ffmpeg)
DVSA_FFPROBE = os.environ.get("DVSA_FFPROBE", "")

# VGGT 3D reconstruction + semantic map (`/videos/vggt-slam/`, apps/videos/vggt_slam.py,
# core/vggt_slam/). Off unless VGGT_ALLOWED; needs the optional stack in requirements/vggt.txt and
# git (upstream repos are downloaded into DVSA_VGGT_HOME at run time). Gated Hugging Face weights
# read HF_TOKEN from the environment. facebook/VGGT-1B is CC-BY-NC-4.0 (non-commercial): keep the
# commercial checkpoint for any deployment. See THIRD_PARTY_NOTICES.md.
VGGT_ALLOWED = os.environ.get("VGGT_ALLOWED", "false")
DVSA_VGGT_ENGINE = os.environ.get("DVSA_VGGT_ENGINE", "onepass")       # "slam" reserved (VGGT-SLAM 2.0)
DVSA_VGGT_CHECKPOINT = os.environ.get("DVSA_VGGT_CHECKPOINT", "facebook/VGGT-1B-Commercial")
DVSA_VGGT_HOME = os.environ.get("DVSA_VGGT_HOME", str(BASE_DIR / "models" / "vggt"))
DVSA_VGGT_REF = os.environ.get("DVSA_VGGT_REF", "main")                # facebookresearch/vggt ref
DVSA_SEMANTIC_VGGT_SLAM_REF = os.environ.get("DVSA_SEMANTIC_VGGT_SLAM_REF", "main")
DVSA_VGGT_UPDATE_HOURS = os.environ.get("DVSA_VGGT_UPDATE_HOURS", "24")  # upstream refresh interval
DVSA_VGGT_FPS = os.environ.get("DVSA_VGGT_FPS", "1.25")                # keyframe sampling rate
DVSA_VGGT_MAX_FRAMES = os.environ.get("DVSA_VGGT_MAX_FRAMES", "60")    # one-pass VRAM bound (8 GB)
DVSA_VGGT_VOXEL_SIZE = os.environ.get("DVSA_VGGT_VOXEL_SIZE", "0.02")  # default fusion voxel size
DVSA_VGGT_PRECISION = os.environ.get("DVSA_VGGT_PRECISION", "bf16")    # aggregator weights on CUDA (fp32 needs >8 GiB)
DVSA_VGGT_WORK_DIR = os.environ.get("DVSA_VGGT_WORK_DIR", "")          # "" = temp dir per job
DVSA_VGGT_MAX_JOBS = os.environ.get("DVSA_VGGT_MAX_JOBS", "1")         # concurrent GPU jobs
DVSA_VGGT_MAX_QUERIES = os.environ.get("DVSA_VGGT_MAX_QUERIES", "5")   # search terms per request
DVSA_VGGT_STAGE_TIMEOUT_S = os.environ.get("DVSA_VGGT_STAGE_TIMEOUT_S", "3600")
DVSA_VGGT_SAS_HOURS = os.environ.get("DVSA_VGGT_SAS_HOURS", "24")

# Orthomosaic (OpenDroneMap) generation from uploaded videos: `/videos/orthomosaic/` and the
# background job started on upload. Needs Docker + the ODM image; when unavailable the job
# just records `failed` and nothing else in the API is affected.
DVSA_ORTHOMOSAIC_AUTO = os.environ.get("DVSA_ORTHOMOSAIC_AUTO", "true")   # background job on upload
DVSA_ORTHOMOSAIC_BACKEND = os.environ.get("DVSA_ORTHOMOSAIC_BACKEND", "docker")
DVSA_ORTHOMOSAIC_IMAGE = os.environ.get("DVSA_ORTHOMOSAIC_IMAGE", "opendronemap/odm:latest")
DVSA_ORTHOMOSAIC_ODM_RUN = os.environ.get("DVSA_ORTHOMOSAIC_ODM_RUN", "")  # native backend run.py
DVSA_ORTHOMOSAIC_LONG_EDGE = os.environ.get("DVSA_ORTHOMOSAIC_LONG_EDGE", "6000")
DVSA_ORTHOMOSAIC_MAX_MEGAPIXELS = os.environ.get("DVSA_ORTHOMOSAIC_MAX_MEGAPIXELS", "64")
DVSA_ORTHOMOSAIC_INTERVAL = os.environ.get("DVSA_ORTHOMOSAIC_INTERVAL", "1")  # seconds between frames
DVSA_ORTHOMOSAIC_MAX_FRAME_SIZE = os.environ.get("DVSA_ORTHOMOSAIC_MAX_FRAME_SIZE", "2560")
DVSA_ORTHOMOSAIC_CONCURRENCY = os.environ.get("DVSA_ORTHOMOSAIC_CONCURRENCY", "4")
DVSA_ORTHOMOSAIC_FAST = os.environ.get("DVSA_ORTHOMOSAIC_FAST", "false")
DVSA_ORTHOMOSAIC_MAX_JOBS = os.environ.get("DVSA_ORTHOMOSAIC_MAX_JOBS", "1")   # concurrent ODM runs
# Empty = temporary work dir, deleted after upload. Set a path to keep the ODM project cache.
DVSA_ORTHOMOSAIC_WORK_DIR = os.environ.get("DVSA_ORTHOMOSAIC_WORK_DIR", "")
# API in a container: the named volume mounted at DVSA_ORTHOMOSAIC_WORK_DIR, so the sibling ODM
# container started through the host's Docker sees the same files (read from the environment).
DVSA_ORTHOMOSAIC_DOCKER_VOLUME = os.environ.get("DVSA_ORTHOMOSAIC_DOCKER_VOLUME", "")
# With a flight record (PUT /orthomosaic/ flight_log): how far ODM may move each GPS position, and
# for a forward-tilted camera, the bottom share of each frame kept (the top sees the horizon).
DVSA_ORTHOMOSAIC_GPS_ACCURACY_M = os.environ.get("DVSA_ORTHOMOSAIC_GPS_ACCURACY_M", "10")
DVSA_ORTHOMOSAIC_MASK_KEEP_BOTTOM = os.environ.get("DVSA_ORTHOMOSAIC_MASK_KEEP_BOTTOM", "0.55")

# Direct-to-cloud uploads (`/media/`), analytics jobs (`/jobs/`) and live alerts
# (`/webhooks/`, `ws/alerts/`, `ws/flights/<id>/telemetry/`). Storage goes through the
# cloud-agnostic core.storage; "azure" reuses the AZURE_STORAGE_* settings above.
DVSA_OBJECT_STORE = os.environ.get("DVSA_OBJECT_STORE", "azure")
DVSA_UPLOAD_SAS_MINUTES = os.environ.get("DVSA_UPLOAD_SAS_MINUTES", "30")
DVSA_UPLOAD_MAX_BYTES = os.environ.get("DVSA_UPLOAD_MAX_BYTES", str(20 * 1024 ** 3))  # 20 GiB
# Shared secret for `/media/events/<provider>/?token=` (e.g. Event Grid BlobCreated); empty = disabled.
DVSA_STORAGE_EVENT_TOKEN = os.environ.get("DVSA_STORAGE_EVENT_TOKEN", "")
DVSA_WEBHOOK_ALLOW_INSECURE_LOCALHOST = os.environ.get("DVSA_WEBHOOK_ALLOW_INSECURE_LOCALHOST", "false")
DVSA_WEBHOOK_TIMEOUT_S = os.environ.get("DVSA_WEBHOOK_TIMEOUT_S", "10")
DVSA_ALERT_MIN_VEHICLES = os.environ.get("DVSA_ALERT_MIN_VEHICLES", "1")  # alert.detection_triggered

# Django Channels: Redis channel layer (same Redis as Celery unless CHANNEL_REDIS_URL is set).
CHANNEL_LAYERS = {
    "default": {
        "BACKEND": "channels_redis.core.RedisChannelLayer",
        "CONFIG": {"hosts": [os.environ.get("CHANNEL_REDIS_URL", CELERY_BROKER_URL)]},
    }
}
