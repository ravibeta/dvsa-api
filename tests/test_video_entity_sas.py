"""The console's video player needs a live read SAS, not the expired one stored at upload."""

from unittest import mock

import pytest
from rest_framework.test import APIClient

from apps.users.models import User
from apps.videos.models import VideoEntity
from apps.videos.serializers import VideoEntitySerializer

STORED = "https://sadronevideo.blob.core.windows.net/input/5/v.mp4?se=2026-09-18T03%3A01%3A58Z&sig=old"


@pytest.fixture
def entity(db):
    e = VideoEntity()
    e.create_video(account_id="5", sas_url=STORED)
    return e


def test_sas_url_is_re_signed(entity):
    with mock.patch("apps.videos.vehicles.fresh_source_url", return_value="https://fresh?sig=new") as fresh:
        data = VideoEntitySerializer(entity).data
    assert data["sas_url"] == "https://fresh?sig=new"
    assert fresh.call_args.args[1] == STORED
    entity.refresh_from_db()
    assert entity.sas_url == STORED                       # the stored value is not modified


def test_failure_falls_back_to_the_stored_url(entity):
    with mock.patch("apps.videos.vehicles.fresh_source_url", side_effect=RuntimeError("no key")):
        assert VideoEntitySerializer(entity).data["sas_url"] == STORED


@pytest.mark.django_db
def test_detail_endpoint_returns_a_playable_url(entity):
    client = APIClient()
    client.force_authenticate(User.objects.create_user(id=5, email="sas@example.com", password="pw-123456"))
    with mock.patch("apps.videos.vehicles.fresh_source_url", return_value="https://fresh?sig=new"):
        res = client.get(f"/api/v1/videos/video-entities/{entity.pk}/")
    assert res.status_code == 200 and res.json()["sas_url"] == "https://fresh?sig=new"


class _Container:
    def __init__(self, existing):
        self.existing = existing

    def get_blob_client(self, name):
        return mock.Mock(exists=lambda: name in self.existing)


def _detail(client, entity, existing):
    container = _Container(existing)
    svc = mock.Mock(get_container_client=lambda c: container)
    with mock.patch("apps.videos.vehicles.fresh_source_url", return_value="https://fresh?sig=new"), \
            mock.patch("core.azure.blob.service_client", return_value=svc), \
            mock.patch("core.azure.blob.read_sas_for_blob", side_effect=lambda cfg, name, **kw: f"https://sa/{name}?sig=p"):
        return client.get(f"/api/v1/videos/video-entities/{entity.pk}/").json()


@pytest.fixture
def client(db):
    c = APIClient()
    c.force_authenticate(User.objects.create_user(id=5, email="poster@example.com", password="pw-123456"))
    return c


def test_detail_poster_prefers_the_first_extracted_frame(client, entity):
    pk = entity.pk
    body = _detail(client, entity, {f"5/images/{pk}/frame0.jpg", f"5/images/{pk}/vggt/data/keyframes/frame_0001.jpg"})
    assert body["poster_url"] == f"https://sa/5/images/{pk}/frame0.jpg?sig=p"


def test_detail_poster_falls_back_to_the_vggt_keyframe_then_none(client, entity):
    pk = entity.pk
    body = _detail(client, entity, {f"5/images/{pk}/vggt/data/keyframes/frame_0001.jpg"})
    assert body["poster_url"] == f"https://sa/5/images/{pk}/vggt/data/keyframes/frame_0001.jpg?sig=p"
    assert _detail(client, entity, set())["poster_url"] is None


def test_list_never_looks_up_posters(client, entity):
    with mock.patch("apps.videos.vehicles.fresh_source_url", return_value="https://fresh?sig=new"), \
            mock.patch("core.azure.blob.service_client") as svc:
        rows = client.get("/api/v1/videos/video-entities/", {"account_id": "5"}).json()
    rows = rows["results"] if isinstance(rows, dict) else rows
    assert rows and "poster_url" not in rows[0]
    svc.assert_not_called()
