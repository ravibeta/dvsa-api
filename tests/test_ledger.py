"""Artifact ledger: the catalog, backfill, and the delete of a video id and everything it has.

Offline: blob storage and the search index are in-memory fakes; the database is the test database.
"""

from __future__ import annotations

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from azure.core.exceptions import ClientAuthenticationError, HttpResponseError, ResourceNotFoundError
from django.test import TestCase, override_settings
from rest_framework.test import APIClient

from apps.users.models import User
from apps.videos import ledger, vggt_slam
from apps.videos.models import ObjectTrack, VideoArtifact, VideoEntity, VideoPurge

CONFIG = SimpleNamespace(storage_account="x", input_container="input", account_key="k")
HOST = "https://x.blob.core.windows.net/input"


class FakeContainer:
    def __init__(self, blobs):
        self.blobs = dict(blobs)  # name -> size
        self.fail_deletes = 0
        self.props_error = None

    def list_blobs(self, name_starts_with=""):
        return [SimpleNamespace(name=n, size=s) for n, s in sorted(self.blobs.items())
                if n.startswith(name_starts_with)]

    def delete_blob(self, name, delete_snapshots=None):
        if self.fail_deletes:
            self.fail_deletes -= 1
            raise HttpResponseError("storage hiccup")
        if name not in self.blobs:
            raise ResourceNotFoundError("gone")
        del self.blobs[name]

    def get_blob_client(self, name):
        def props():
            if self.props_error:
                raise self.props_error
            if name not in self.blobs:
                raise ResourceNotFoundError("gone")
            return {"size": self.blobs[name]}
        return SimpleNamespace(get_blob_properties=props)


class FakeSearch:
    def __init__(self, docs):
        self.docs = list(docs)  # dicts with id, account_id, path, video_id
        self.filters = []

    def _match(self, d, flt):
        a = flt.split("account_id eq '")[1].split("'")[0]
        v = flt.split("video_id eq '")[1].split("'")[0]
        return d["account_id"] == a and (d["path"].startswith(f"{a}/images/{v}/") or d.get("video_id") == v)

    def search(self, search_text, filter, select, top, include_total_count=False):
        self.filters.append(filter)
        hits = [d for d in self.docs if self._match(d, filter)]
        if include_total_count:
            return SimpleNamespace(get_count=lambda: len(hits))
        return hits[:top]

    def delete_documents(self, documents):
        ids = {d["id"] for d in documents}
        self.docs = [d for d in self.docs if d["id"] not in ids]


class LedgerFixture(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(id=5, email="ledger@example.com", password="testpass123",
                                             first_name="Le", last_name="Dger")
        User.objects.create_user(id=6, email="other@example.com", password="testpass123",
                                 first_name="Ot", last_name="Her")
        # bulk_create sends no post_save, so no indexing or orthomosaic job starts.
        self.video, self.sibling, self.foreign = VideoEntity.objects.bulk_create([
            VideoEntity(account_id="5", sas_url=f"{HOST}/5/aaa.mp4?sig=s"),
            VideoEntity(account_id="5", sas_url=f"{HOST}/5/bbb.mp4?sig=s"),
            VideoEntity(account_id="6", sas_url=f"{HOST}/6/ccc.mp4?sig=s")])
        v, s, f = self.video.pk, self.sibling.pk, self.foreign.pk
        self.container = FakeContainer({
            "5/aaa.mp4": 100, "5/bbb.mp4": 100, "6/ccc.mp4": 100,
            f"5/images/{v}/frame0.jpg": 10, f"5/images/{v}/frame1.jpg": 10,
            f"5/images/{v}/corners/1-bottom-left.jpg": 5,
            f"5/images/{v}/orthomosaic.jpg": 50, f"5/images/{v}/flight_record.txt": 3,
            f"5/images/{v}/vggt/manifest.json": 2, f"5/images/{v}/vggt/output/occupancy_grid.png": 7,
            f"5/images/{v}/vehicles/vehicles_tracked.mp4": 40, f"5/images/{v}/vehicles/vehicles_tracking.json": 4,
            f"5/images/{v}/vehicles/vehicles_tracked_0-30.mp4": 20,
            f"5/images/{v}/vehicles/thumbs/track_001.jpg": 1,
            f"5/images/{v}/objects/heatmap_activity.png": 6,
            f"5/images/{s}/frame0.jpg": 10, f"5/images/{s}0/frame0.jpg": 10,
            f"6/images/{f}/frame0.jpg": 10})
        self.search = FakeSearch([
            {"id": "a", "account_id": "5", "path": f"5/images/{v}/frame0.jpg"},
            {"id": "b", "account_id": "5", "path": "elsewhere", "video_id": str(v)},
            {"id": "c", "account_id": "5", "path": f"5/images/{s}/frame0.jpg"},
            {"id": "d", "account_id": "6", "path": f"6/images/{f}/frame0.jpg"}])
        ObjectTrack.objects.bulk_create([
            ObjectTrack(account_id="5", video=v_, source="vehicles", track_no=1, object_class="car", first_t=0.0,
                        last_t=1.0, duration_s=1.0, dominant_state="MOVING") for v_ in (self.video, self.sibling)])
        svc = SimpleNamespace(get_container_client=lambda name: self.container)
        self.patches = [patch("core.azure.config.AzureEnvironmentConfig.from_settings", return_value=CONFIG),
                        patch("core.azure.blob.service_client", return_value=svc),
                        patch.object(ledger, "_search_client", lambda account_id: self.search),
                        patch.object(ledger, "_spawn", lambda pk: None)]
        for p in self.patches:
            p.start()
        self.addCleanup(lambda: [p.stop() for p in self.patches])
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)


# ----- catalog ----------------------------------------------------------------------------------
class RecordTests(LedgerFixture):
    def test_rerun_updates_its_row(self):
        ledger.record("5", self.video.pk, "orthomosaic", "a.jpg", size_bytes=1)
        ledger.record("5", self.video.pk, "orthomosaic", "a.jpg", size_bytes=2)
        rows = VideoArtifact.objects.filter(video_pk=self.video.pk, kind="orthomosaic")
        assert rows.count() == 1 and rows.get().size_bytes == 2

    def test_variants_are_separate_and_depends_on_links(self):
        ledger.record("5", self.video.pk, "reconstruction", "vggt/")
        ledger.record("5", self.video.pk, "heatmap", "h1", variant="activity")
        row = ledger.record("5", self.video.pk, "heatmap", "h2", variant="dwell", depends_on=("reconstruction",))
        assert VideoArtifact.objects.filter(kind="heatmap").count() == 2
        assert [d.kind for d in row.depends_on.all()] == ["reconstruction"]

    def test_no_video_is_not_recorded(self):
        assert ledger.record("5", 0, "corners", "x") is None
        assert not VideoArtifact.objects.exists()

    def test_a_failing_record_never_raises(self):
        with patch.object(VideoArtifact.objects, "update_or_create", side_effect=RuntimeError("db down")):
            assert ledger.record("5", self.video.pk, "corners", "x") is None

    def test_heatmap_producer_records(self):
        from apps.videos.object_views import ObjectHeatmapAPIView

        with patch("core.azure.blob.put_blob_and_sas", return_value="https://sas"):
            ObjectHeatmapAPIView._store({"account_id": "5", "video": self.video.pk}, "dwell", b"png")
        row = VideoArtifact.objects.get(kind="heatmap", variant="dwell")
        assert row.location == f"5/images/{self.video.pk}/objects/heatmap_dwell.png" and row.size_bytes == 3

    def test_corners_producer_records(self):
        frames = [(f"{i}-c", b"jpg", {}) for i in range(4)]
        with patch("core.azure.blob.download_blob_to_temp", return_value=os.devnull), \
                patch("core.azure.survey_corners.extract_corner_frames", return_value=frames), \
                patch("core.azure.blob.put_blob_and_sas", return_value="https://sas"), \
                patch("os.remove"):
            r = self.client.put("/api/v1/videos/corners/", {"account_id": "5", "video_id": self.video.pk},
                                format="json")
        assert r.status_code == 200
        assert VideoArtifact.objects.get(kind="corners").items == 4

    def test_ingest_records_keyframes_and_frame_docs(self):
        from core.azure import blob as blob_mod
        from core.azure.session import SessionAzureEnvironment as AzureEnvironment

        env = AzureEnvironment.__new__(AzureEnvironment)
        env.index_name, env.config = "dvsa-index-s-5", CONFIG
        with patch.object(AzureEnvironment, "video_indexer", SimpleNamespace(configured=False)), \
                patch.object(blob_mod, "get_uploaded_frames", return_value=3), \
                patch.object(blob_mod, "get_image_blob_url", return_value="u"), \
                patch.object(AzureEnvironment, "vectorize_and_index_frame", return_value={}):
            env.ingest_video("sas", "5", self.video.pk)
        assert VideoArtifact.objects.get(kind="keyframes").items == 3
        docs = VideoArtifact.objects.get(kind="frame_docs")
        assert docs.store == "index" and docs.location == "dvsa-index-s-5" and docs.items == 3


# ----- backfill ---------------------------------------------------------------------------------
class BackfillTests(LedgerFixture):
    def test_classify(self):
        assert ledger.classify("vehicles/vehicles_tracked_0-30.mp4") == ("tracked_video", "0-30")
        assert ledger.classify("vehicles/vehicles_tracking.json") == ("tracking_report", "")
        assert ledger.classify("objects/heatmap_paths.png") == ("heatmap", "paths")
        assert ledger.classify("frame12.jpg") == ("keyframes", "")
        assert ledger.classify("vggt/data/keyframes/frame_0001.jpg") == ("reconstruction", "")
        assert ledger.classify("orthomosaic_check.json") == ("other", "orthomosaic_check.json")

    def test_backfill_finds_every_kind(self):
        out = ledger.backfill(CONFIG, self.video)
        kinds = set(VideoArtifact.objects.filter(video_pk=self.video.pk).values_list("kind", flat=True))
        assert kinds == {"keyframes", "corners", "orthomosaic", "flight_log", "reconstruction", "tracked_video",
                         "tracking_report", "thumbnails", "heatmap", "tracks", "frame_docs"}
        assert VideoArtifact.objects.get(kind="keyframes").items == 2
        assert VideoArtifact.objects.filter(kind="tracked_video").count() == 2  # whole video and 0-30 s
        assert VideoArtifact.objects.get(kind="frame_docs", variant="azure").items == 2
        assert "source_missing" not in out

    def test_backfill_stays_inside_the_account(self):
        ledger.backfill(CONFIG, self.video)
        assert not VideoArtifact.objects.exclude(video_pk=self.video.pk).exists()

    def test_missing_source_starts_a_delete(self):
        del self.container.blobs["5/aaa.mp4"]
        out = ledger.backfill(CONFIG, self.video)
        assert out["source_missing"] is True
        assert VideoEntity.all_objects.get(pk=self.video.pk).status == VideoEntity.Status.DELETING

    def test_auth_error_is_never_missing(self):
        self.container.props_error = ClientAuthenticationError("Signature did not match")
        out = ledger.backfill(CONFIG, self.video)
        assert "source_missing" not in out
        assert VideoEntity.objects.filter(pk=self.video.pk).exists()


# ----- delete -----------------------------------------------------------------------------------
class DeleteTests(LedgerFixture):
    def _delete(self):
        return ledger.request_delete(self.video, wait=True)

    def test_purge_removes_everything_for_that_video_only(self):
        ledger.record("5", self.video.pk, "orthomosaic", "o")
        ledger.record("5", self.sibling.pk, "orthomosaic", "o")
        purge = self._delete()
        assert purge.state == VideoPurge.State.DONE, purge.last_error
        v, s = self.video.pk, self.sibling.pk
        assert not any(n.startswith(f"5/images/{v}/") for n in self.container.blobs)
        assert "5/aaa.mp4" not in self.container.blobs
        assert {"5/bbb.mp4", "6/ccc.mp4", f"5/images/{s}/frame0.jpg", f"5/images/{s}0/frame0.jpg"} \
            <= set(self.container.blobs)
        assert sorted(d["id"] for d in self.search.docs) == ["c", "d"]
        assert not ObjectTrack.objects.filter(video_id=v).exists()
        assert ObjectTrack.objects.filter(video_id=s).exists()
        assert not VideoEntity.all_objects.filter(pk=v).exists()
        assert VideoEntity.objects.filter(pk=s).exists()
        assert not VideoArtifact.objects.filter(video_pk=v).exists()
        assert VideoArtifact.objects.filter(video_pk=s).exists()

    def test_deleting_video_is_hidden_everywhere(self):
        with patch.object(ledger, "run_purge"):
            ledger.request_delete(self.video)
        assert not VideoEntity.objects.filter(pk=self.video.pk).exists()
        ids = [row["id"] for row in self.client.get("/api/v1/videos/video-entities/?account_id=5").json()]
        assert self.video.pk not in ids and self.sibling.pk in ids
        assert self.client.get(f"/api/v1/videos/video-entities/{self.video.pk}/").status_code == 404
        r = self.client.get(f"/api/v1/videos/objects/?account_id=5&video_id={self.video.pk}")
        assert r.status_code == 404

    def test_a_failed_step_leaves_it_deleting_and_a_retry_finishes(self):
        self.container.fail_deletes = 1
        purge = self._delete()
        assert purge.state == VideoPurge.State.PENDING and "blobs" in purge.last_error
        assert VideoEntity.all_objects.get(pk=self.video.pk).status == VideoEntity.Status.DELETING
        purge = ledger.run_purge(purge.pk)
        assert purge.state == VideoPurge.State.DONE and purge.attempts == 2
        assert not VideoEntity.all_objects.filter(pk=self.video.pk).exists()

    def test_passes_are_idempotent(self):
        purge = self._delete()
        blobs = dict(self.container.blobs)
        again = ledger.run_purge(purge.pk)
        assert again.state == VideoPurge.State.DONE and again.attempts == 1
        assert self.container.blobs == blobs

    def test_row_waits_for_a_running_job(self):
        key = ("5", str(self.video.pk))
        with vggt_slam._guard:
            vggt_slam._active.add(key)
        try:
            purge = self._delete()
            assert purge.state == VideoPurge.State.PENDING and "reconstruction" in purge.last_error
            assert VideoEntity.all_objects.filter(pk=self.video.pk).exists()
            # the job finishes and leaves a late output; the next pass removes it with the row
            self.container.blobs[f"5/images/{self.video.pk}/vggt/late.json"] = 1
        finally:
            with vggt_slam._guard:
                vggt_slam._active.discard(key)
        purge = ledger.run_purge(purge.pk)
        assert purge.state == VideoPurge.State.DONE
        assert f"5/images/{self.video.pk}/vggt/late.json" not in self.container.blobs

    def test_shared_source_is_kept(self):
        VideoEntity.objects.filter(pk=self.sibling.pk).update(sas_url=f"{HOST}/5/aaa.mp4?sig=t")
        purge = self._delete()
        assert purge.state == VideoPurge.State.DONE
        assert "5/aaa.mp4" in self.container.blobs and "kept" in purge.steps["source"]

    def test_source_outside_the_account_is_never_deleted(self):
        VideoEntity.objects.filter(pk=self.video.pk).update(sas_url=f"{HOST}/6/ccc.mp4")
        self.video.refresh_from_db()
        purge = self._delete()
        assert "6/ccc.mp4" in self.container.blobs and "skipped" in purge.steps["source"]

    def test_work_dirs_are_removed(self):
        with tempfile.TemporaryDirectory() as root:
            work = os.path.join(root, f"5-{self.video.pk}")
            os.makedirs(work)
            open(os.path.join(work, "source.mp4"), "wb").close()
            with override_settings(DVSA_ORTHOMOSAIC_WORK_DIR=root):
                purge = self._delete()
            assert purge.state == VideoPurge.State.DONE and not os.path.exists(work)

    def test_pgvector_skipped_when_not_configured(self):
        with override_settings(DVSA_PGVECTOR_URL=""):
            purge = self._delete()
        assert purge.steps["pgvector"] == {"skipped": "pgvector is not configured"}


class DeleteEndpointTests(LedgerFixture):
    def test_delete_answers_202_then_404(self):
        url = f"/api/v1/videos/video-entities/{self.video.pk}/"
        r = self.client.delete(url)
        assert r.status_code == 202 and r.json()["status"] == "Deleting"
        assert VideoEntity.all_objects.get(pk=self.video.pk).status == VideoEntity.Status.DELETING
        r = self.client.delete(url)  # a retry, while still deleting
        assert r.status_code == 202
        purge = VideoPurge.objects.get(video_pk=self.video.pk)
        ledger.run_purge(purge.pk)
        assert self.client.delete(url).status_code == 404

    def test_another_accounts_video_is_refused(self):
        r = self.client.delete(f"/api/v1/videos/video-entities/{self.foreign.pk}/")
        assert r.status_code == 404
        assert VideoEntity.objects.filter(pk=self.foreign.pk).exists()

    def test_source_and_status_are_read_only(self):
        r = self.client.patch(f"/api/v1/videos/video-entities/{self.video.pk}/",
                              {"sas_url": f"{HOST}/5/bbb.mp4", "status": "Deleting", "account_id": "5"},
                              format="json")
        assert r.status_code == 200
        self.video.refresh_from_db()
        assert self.video.sas_url.startswith(f"{HOST}/5/aaa.mp4") and self.video.status != "Deleting"

    def test_no_endpoint_deletes_a_file(self):
        from django.urls import get_resolver

        names = [str(p.pattern) for p in get_resolver().url_patterns]
        assert not any("purge" in n or "source" in n for n in names)


@override_settings(DVSA_PGVECTOR_URL="")
class CommandTests(LedgerFixture):
    def test_purge_command_and_pending(self):
        from io import StringIO

        from django.core.management import call_command

        self.container.fail_deletes = 1
        out = StringIO()
        call_command("ledger_purge", "--account", "5", "--video", str(self.video.pk), stdout=out)
        assert "pending" in out.getvalue()
        out = StringIO()
        call_command("ledger_purge", "--pending", stdout=out)
        assert "done" in out.getvalue()
        assert not VideoEntity.all_objects.filter(pk=self.video.pk).exists()

    def test_backfill_command(self):
        from io import StringIO

        from django.core.management import call_command

        out = StringIO()
        call_command("ledger_backfill", "--account", "5", stdout=out)
        assert VideoArtifact.objects.filter(video_pk=self.sibling.pk, kind="keyframes").exists()
        assert not VideoArtifact.objects.filter(account_id="6").exists()
