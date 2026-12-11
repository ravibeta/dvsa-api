"""Per-user isolation: a signed-in user only ever sees or acts on their own account.

Accounts are keyed on the Django user (``account_id == str(user.pk)``). Another user's
``account_id`` is refused with 403 on every account-scoped endpoint, and another user's
video is a 404 on ``video-entities`` (so ids can't be probed).
"""

from __future__ import annotations

import pytest
from django.test import override_settings
from rest_framework.test import APIClient

from apps.users.models import User
from apps.videos.models import VideoEntity
from core.permissions import IsAccountOwner

pytestmark = pytest.mark.django_db

ENTITIES = "/api/v1/videos/video-entities/"


def _video(account: str) -> VideoEntity:
    with override_settings(DVSA_ORTHOMOSAIC_AUTO="false"):
        entity = VideoEntity()
        entity.create_video(account_id=account,
                            sas_url=f"https://sadronevideo.blob.core.windows.net/input/{account}/v.mp4")
    return entity


@pytest.fixture
def alice():
    return User.objects.create_user(id=2, email="alice@example.com", password="pw-123456")


@pytest.fixture
def bob():
    return User.objects.create_user(id=3, email="bob@example.com", password="pw-123456")


@pytest.fixture
def as_alice(alice):
    client = APIClient()
    client.force_authenticate(alice)
    return client


@pytest.fixture
def videos(alice, bob):
    return {"alice": _video("2"), "bob": _video("3")}


def test_list_shows_only_own_videos(as_alice, videos):
    rows = as_alice.get(ENTITIES, {"account_id": "2"}).json()
    assert [r["id"] for r in rows] == [videos["alice"].pk]


def test_list_for_another_account_is_forbidden(as_alice, videos):
    assert as_alice.get(ENTITIES, {"account_id": "3"}).status_code == 403


def test_another_users_video_is_not_found(as_alice, videos):
    bob_url = f"{ENTITIES}{videos['bob'].pk}/"
    assert as_alice.get(bob_url).status_code == 404
    assert as_alice.patch(bob_url, {"status": "failed"}, format="json").status_code == 404
    assert as_alice.delete(bob_url).status_code == 404
    assert VideoEntity.objects.filter(pk=videos["bob"].pk).exists()


def test_own_video_detail_still_works(as_alice, videos):
    res = as_alice.get(f"{ENTITIES}{videos['alice'].pk}/")
    assert res.status_code == 200 and res.json()["account_id"] == "2"


def test_cannot_move_own_video_to_another_account(as_alice, videos):
    url = f"{ENTITIES}{videos['alice'].pk}/"
    assert as_alice.patch(url, {"account_id": "3"}, format="json").status_code == 403
    videos["alice"].refresh_from_db()
    assert videos["alice"].account_id == "2"


def test_create_for_another_account_is_forbidden(as_alice):
    assert as_alice.post(ENTITIES, {"account_id": "3"}, format="json").status_code == 403
    assert not VideoEntity.objects.filter(account_id="3").exists()


@pytest.mark.parametrize("method,url", [
    ("put", "/api/v1/videos/chat/"),
    ("put", "/api/v1/videos/baseline-test/"),
    ("put", "/api/v1/videos/corners/"),
    ("put", "/api/v1/videos/orthomosaic/"),
    ("get", "/api/v1/videos/orthomosaic/"),
    ("post", "/api/v1/videos/extract-frames/"),
    ("put", "/api/v1/videos/vehicles/"),
    ("get", "/api/v1/videos/vehicles/"),
    ("put", "/api/v1/videos/vggt-slam/"),
    ("get", "/api/v1/videos/vggt-slam/"),
    ("post", "/api/v1/videos/upload-video/"),
])
def test_every_account_scoped_endpoint_refuses_another_account(as_alice, videos, method, url):
    payload = {"account_id": "3", "video_id": videos["bob"].pk, "query": "cars"}
    if method == "get":
        res = as_alice.get(url, payload)
    else:
        fmt = "multipart" if url.endswith("upload-video/") else "json"
        res = getattr(as_alice, method)(url, payload, format=fmt)
    assert res.status_code == 403, (url, res.content)


def test_anonymous_requests_are_rejected(videos):
    assert APIClient().get(ENTITIES, {"account_id": "2"}).status_code in (401, 403)


class _Req:
    def __init__(self, user, query=None, data=None):
        self.user, self.query_params, self.data = user, query or {}, data or {}


def test_permission_allows_own_or_missing_account(alice):
    perm = IsAccountOwner()
    assert perm.has_permission(_Req(alice), None)
    assert perm.has_permission(_Req(alice, {"account_id": "2"}), None)
    assert perm.has_permission(_Req(alice, data={"account_id": 2}), None)
    assert not perm.has_permission(_Req(alice, {"account_id": "3"}), None)
    assert not perm.has_permission(_Req(alice, {"account_id": "2"}, {"account_id": "3"}), None)
