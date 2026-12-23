"""Testing Django settings for DVSA API."""

from .base import *

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': ':memory:',
    }
}

class DisableMigrations:
    def __contains__(self, item):
        return True
    def __getitem__(self, item):
        return None

MIGRATION_MODULES = DisableMigrations()

PASSWORD_HASHERS = [
    'django.contrib.auth.hashers.MD5PasswordHasher',
]

REST_FRAMEWORK['DEFAULT_THROTTLE_CLASSES'] = ()

CACHES = {
    'default': {
        'BACKEND': 'django.core.cache.backends.locmem.LocMemCache',
        'LOCATION': 'test-cache',
    }
}

CELERY_TASK_ALWAYS_EAGER = True
CELERY_TASK_EAGER_PROPAGATES = True

SENTRY_DSN = None

# Never start ODM jobs from VideoEntity signals during tests.
DVSA_ORTHOMOSAIC_AUTO = "false"

# Never call a real Ollama from the chat endpoint during tests (tests turn it on explicitly).
DVSA_CHAT_QWEN_REFINE = "false"
# The chat guard runs in tests, but without loading Defender's model (tests that need it
# turn it on or patch the scan).
DVSA_CHAT_GUARD_DEFENDER = "false"

# No local pgvector index in tests (tests that need it patch the store).
DVSA_LOCAL_RAG = "false"
DVSA_PGVECTOR_URL = ""

# WebSocket tests run against an in-process channel layer (no Redis).
CHANNEL_LAYERS = {"default": {"BACKEND": "channels.layers.InMemoryChannelLayer"}}
