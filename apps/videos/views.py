"""Video views."""

from __future__ import annotations

import datetime
import json
import logging
import os
import re
import subprocess
import tempfile
import uuid

from django.conf import settings
from django.core.exceptions import ValidationError
from rest_framework import generics, permissions, status, viewsets
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from core.azure import AzureEnvironmentConfig, create_session_azure_environment
from core.azure import synth_screen
from core.pagination import StandardResultsSetPagination
from core.permissions import IsAccountOwner, IsOwnerOrReadOnly

from .models import ImageEntity, Video, VideoEntity
from .serializers import (FrameExtractRequestSerializer, FrameResultSerializer,
                          VideoEntitySerializer, VideoSerializer)

logger = logging.getLogger("apps.videos")


class VideoListCreateView(generics.ListCreateAPIView):
    """List all videos or create a new video."""

    serializer_class = VideoSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return Video.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)


class VideoRetrieveUpdateDestroyView(generics.RetrieveUpdateDestroyAPIView):
    """Retrieve, update or delete a video."""

    serializer_class = VideoSerializer
    permission_classes = [permissions.IsAuthenticated, IsOwnerOrReadOnly]

    def get_queryset(self):
        return Video.objects.filter(user=self.request.user)


class VideoProcessView(APIView):
    """Trigger video processing."""

    permission_classes = [permissions.IsAuthenticated]

    def post(self, request, pk):
        try:
            video = Video.objects.get(pk=pk, user=request.user)
            video.status = 'processing'
            video.save()
            return Response(
                {'message': 'Video processing started', 'status': video.status},
                status=status.HTTP_200_OK
            )
        except Video.DoesNotExist:
            return Response({'error': 'Video not found'}, status=status.HTTP_404_NOT_FOUND)


# ==========================================================================
# Account-scoped pipeline (ported from ezvision my_droneworld_api/videos)
# ==========================================================================


class VideoEntityViewSet(viewsets.ModelViewSet):
    """CRUD for account-scoped VideoEntity rows."""

    serializer_class = VideoEntitySerializer
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def get_queryset(self):
        # Only the caller's own account: another user's video is a 404 (not 403), so ids
        # can't be probed. IsAccountOwner already refuses a foreign account_id.
        return VideoEntity.objects.filter(account_id=str(self.request.user.pk))

    def list(self, request, *args, **kwargs):
        qs = self.get_queryset() if request.query_params.get("account_id") \
            else VideoEntity.objects.none()
        return Response(self.get_serializer(qs, many=True).data, status=status.HTTP_200_OK)

    def create(self, request, *args, **kwargs):
        video = VideoEntity()
        video.create_video(account_id=str(request.user.pk))
        return Response(self.get_serializer(video).data, status=status.HTTP_201_CREATED)

    def destroy(self, request, *args, **kwargs):
        """Delete a video id and, eventually, everything it has (see :mod:`apps.videos.ledger`).

        The video is hidden at once; its artifacts, source file and row follow in the background.
        Answers ``202`` with the progress; calling again retries and shows progress; ``404`` once gone.
        """
        from . import ledger  # noqa: PLC0415

        entity = VideoEntity.all_objects.filter(pk=kwargs.get("pk"), account_id=str(request.user.pk)).first()
        if entity is None:
            return Response({"error": "video not found"}, status=status.HTTP_404_NOT_FOUND)
        purge = ledger.request_delete(entity)
        return Response({"id": entity.pk, "status": VideoEntity.Status.DELETING, "delete": purge.state,
                         "attempts": purge.attempts, "waitingOn": purge.last_error or None},
                        status=status.HTTP_202_ACCEPTED)


# --------------------------------------------------------------------------
# Hardened video-upload validation helpers.
#
# The original VideoUploadAPIView trusted the client-supplied filename and
# Content-Type, had no size limit, no real MP4 structural validation, no
# authorization check on account_id (IDOR), and leaked raw exception text
# to clients. The helpers below and the rewritten view fix each of these.
# See the constants/comments for what to tune for your deployment.
# --------------------------------------------------------------------------

MAX_UPLOAD_BYTES = 500 * 1024 * 1024          # 500 MB hard cap
MAX_DURATION_SECONDS = 60 * 30                # 30 minutes
MAX_WIDTH = 7680                              # 8K ceiling
MAX_HEIGHT = 4320
MIN_WIDTH = 16
MIN_HEIGHT = 16

# MP4/ISO-BMFF "major brand" values accepted. Reject exotic/legacy
# container flavors even if they technically parse as ISO-BMFF.
ALLOWED_FTYP_BRANDS = {
    b"isom", b"iso2", b"mp41", b"mp42", b"avc1",
    b"M4V ", b"M4VH", b"M4VP", b"dash", b"mp71",
}

# Codec allowlist as reported by ffprobe's codec_name.
ALLOWED_VIDEO_CODECS = {"h264", "hevc", "h265"}
ALLOWED_AUDIO_CODECS = {"aac", "mp3", "ac3", "eac3", None}  # None = no audio track

# ffprobe/ffmpeg format_name values that count as "this is really MP4-ish".
ALLOWED_FFPROBE_FORMATS = {"mov,mp4,m4a,3gp,3g2,mj2"}

ACCOUNT_ID_RE = re.compile(r"^[0-9]{1,20}$")

FFPROBE_TIMEOUT_SECONDS = 15


class VideoValidationError(ValidationError):
    """Raised when an uploaded file fails MP4 validation."""


def _sniff_mp4_ftyp(path: str) -> None:
    """Verify the file starts with a well-formed ISO-BMFF ``ftyp`` box.

    Cheap first-pass check performed before handing the file to any
    heavier tool (ffprobe, the Azure pipeline). Rejects obvious non-MP4
    content (renamed images/executables/text files/etc.) without needing
    to fully parse the container.
    """
    with open(path, "rb") as fh:
        header = fh.read(12)

    if len(header) < 12:
        raise VideoValidationError("File is too small to be a valid MP4.")

    box_size = int.from_bytes(header[0:4], "big")
    box_type = header[4:8]
    brand = header[8:12]

    if box_type != b"ftyp":
        raise VideoValidationError(
            "File does not start with an MP4 'ftyp' box; not a valid MP4."
        )
    if box_size < 8:
        raise VideoValidationError("Malformed MP4 header (invalid box size).")
    if brand not in ALLOWED_FTYP_BRANDS:
        raise VideoValidationError(f"Unsupported MP4 major brand: {brand!r}.")


def _probe_with_ffprobe(path: str) -> dict:
    """Run ffprobe (argument list, no shell) and return parsed JSON.

    Raises VideoValidationError on any structural problem. Never invokes
    a shell and never interpolates ``path`` into a shell string, so there
    is no command-injection surface regardless of filename content.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        path,
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=FFPROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise VideoValidationError("Video inspection tool unavailable.") from exc
    except subprocess.TimeoutExpired as exc:
        raise VideoValidationError("Video inspection timed out.") from exc

    if result.returncode != 0:
        raise VideoValidationError("File could not be parsed as a valid video.")

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise VideoValidationError("Video metadata was unreadable.") from exc

    fmt = data.get("format", {})
    format_name = fmt.get("format_name", "")
    if not any(name in format_name for name in ALLOWED_FFPROBE_FORMATS):
        raise VideoValidationError(f"Unsupported container format: {format_name!r}.")

    try:
        duration = float(fmt.get("duration", "0"))
    except (TypeError, ValueError):
        duration = 0.0
    if duration <= 0:
        raise VideoValidationError("Video has no readable duration.")
    if duration > MAX_DURATION_SECONDS:
        raise VideoValidationError(
            f"Video exceeds maximum duration of {MAX_DURATION_SECONDS} seconds."
        )

    streams = data.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    if not video_streams:
        raise VideoValidationError("No video stream found in file.")

    for vs in video_streams:
        codec = vs.get("codec_name")
        if codec not in ALLOWED_VIDEO_CODECS:
            raise VideoValidationError(f"Unsupported video codec: {codec!r}.")
        width, height = vs.get("width", 0), vs.get("height", 0)
        if not (MIN_WIDTH <= width <= MAX_WIDTH) or not (MIN_HEIGHT <= height <= MAX_HEIGHT):
            raise VideoValidationError(
                f"Video resolution {width}x{height} outside allowed bounds."
            )

    for a_stream in audio_streams:
        codec = a_stream.get("codec_name")
        if codec not in ALLOWED_AUDIO_CODECS:
            raise VideoValidationError(f"Unsupported audio codec: {codec!r}.")

    return data


def _sanitize_display_name(original_name: str) -> str:
    """Produce a safe *display* filename. Never used for storage paths."""
    base = os.path.basename(original_name or "video.mp4")
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    return base[:200] or "video.mp4"


def _validate_account_id(raw_account_id) -> int:
    if raw_account_id is None or not ACCOUNT_ID_RE.match(str(raw_account_id)):
        raise VideoValidationError("Invalid account_id.")
    return int(raw_account_id)


class VideoUploadAPIView(APIView):
    """Upload a video to the ``sadronevideo`` account and register a VideoEntity.

    Saving the VideoEntity fires the ``post_save`` signal, which runs the Azure
    ingestion/indexing pipeline (see ``apps/videos/signals.py``).

    Hardened against: oversized uploads, non-MP4/renamed/malformed files,
    disallowed codecs/resolution/duration, blob-path injection via the
    client filename, and information disclosure on error.
    """

    parser_classes = (MultiPartParser, FormParser)
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "video-upload"

    def post(self, request, format=None):
        file_obj = request.FILES.get("file")
        raw_account_id = request.data.get("account_id")

        if not file_obj or not raw_account_id:
            return Response({"error": "file and account_id are required"},
                             status=status.HTTP_400_BAD_REQUEST)

        try:
            account_id = _validate_account_id(raw_account_id)
        except VideoValidationError:
            return Response({"error": "Invalid account_id."},
                             status=status.HTTP_400_BAD_REQUEST)

        # Declared size check (cheap, first line of defense — a lying
        # Content-Length is still bounded by the streamed-bytes check below).
        declared_size = getattr(file_obj, "size", None)
        if declared_size is not None and declared_size > MAX_UPLOAD_BYTES:
            return Response(
                {"error": f"File exceeds maximum size of {MAX_UPLOAD_BYTES} bytes."},
                status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            )

        display_name = _sanitize_display_name(file_obj.name)

        with tempfile.TemporaryDirectory(prefix="upload_") as tmp_dir:
            tmp_path = os.path.join(tmp_dir, "upload.mp4")

            try:
                written = self._write_capped(file_obj, tmp_path, MAX_UPLOAD_BYTES)
            except VideoValidationError as exc:
                return Response({"error": str(exc)},
                                 status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)
            finally:
                file_obj.seek(0)

            if written == 0:
                return Response({"error": "Uploaded file is empty."},
                                 status=status.HTTP_400_BAD_REQUEST)

            try:
                _sniff_mp4_ftyp(tmp_path)
                _probe_with_ffprobe(tmp_path)
            except VideoValidationError as exc:
                logger.info("rejecting upload %s: %s", display_name, exc)
                return Response({"error": f"Invalid MP4 file: {exc}"},
                                 status=status.HTTP_400_BAD_REQUEST)

            # Content-moderation screen (distinct from the structural/security
            # validation above). Intentionally fail-open per product policy:
            # a missing screening toolchain should not block legitimate
            # uploads. This is NOT a security control, so fail-open here is
            # acceptable in a way it would not be for the checks above.
            verdict = self._screen_video(tmp_path)
            if verdict in synth_screen.FABRICATED_VERDICTS:
                logger.info("rejecting upload %s: screened as %s", display_name, verdict)
                return Response(
                    {"error": "This video appears to be AI-generated or fabricated "
                              "and cannot be uploaded. Only camera-captured drone "
                              "footage is accepted.",
                     "verdict": verdict},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            try:
                sas_url = self._upload_to_blob(account_id, tmp_path, display_name)
            except Exception:  # noqa: BLE001
                logger.exception("video upload to blob storage failed")
                return Response({"error": "Upload failed. Please try again."},
                                 status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        try:
            video = VideoEntity()
            video.create_video(account_id=account_id, sas_url=sas_url)
            return Response(VideoEntitySerializer(video).data,
                             status=status.HTTP_201_CREATED)
        except Exception:  # noqa: BLE001
            logger.exception("video entity creation failed after successful upload")
            return Response({"error": "Upload succeeded but registration failed."},
                             status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _write_capped(file_obj, dest_path: str, max_bytes: int) -> int:
        """Stream ``file_obj`` to ``dest_path``, aborting if it exceeds
        ``max_bytes``. Guards against a spoofed/absent Content-Length by
        enforcing the cap against bytes actually written, not the
        declared size.
        """
        written = 0
        fd = os.open(dest_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as out:
                for chunk in file_obj.chunks():
                    written += len(chunk)
                    if written > max_bytes:
                        raise VideoValidationError(
                            f"File exceeds maximum size of {max_bytes} bytes."
                        )
                    out.write(chunk)
        except VideoValidationError:
            raise
        return written

    @staticmethod
    def _screen_video(tmp_path: str) -> str:
        # Screening can be disabled entirely via settings; when off, uploads
        # bypass the synth screen and are treated as camera footage.
        if not getattr(settings, "VIDEO_SYNTH_SCREEN_ENABLED", True):
            return "camera"
        try:
            return synth_screen.screen(tmp_path).get("verdict", "camera")
        except Exception:  # noqa: BLE001
            logger.exception("video screening failed; allowing upload (fail-open)")
            return "camera"

    @staticmethod
    def _upload_to_blob(account_id: int, tmp_path: str, display_name: str) -> str:
        """Upload the validated temp file under a server-generated blob
        name (never the client-supplied filename) and return a
        short-lived read SAS URL.
        """
        from azure.storage.blob import BlobSasPermissions, generate_blob_sas
        from core.azure.blob import service_client

        cfg = AzureEnvironmentConfig.from_settings()
        svc = service_client(cfg)

        safe_ext = ".mp4"
        blob_name = f"{account_id}/{uuid.uuid4().hex}{safe_ext}"

        with open(tmp_path, "rb") as fh:
            svc.get_blob_client(container=cfg.input_container, blob=blob_name).upload_blob(
                fh,
                overwrite=False,  # server-generated name is unique; never clobber
                metadata={"original_filename": display_name},
            )

        sas_token = generate_blob_sas(
            account_name=cfg.storage_account,
            container_name=cfg.input_container,
            blob_name=blob_name,
            account_key=cfg.account_key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.datetime.utcnow() + datetime.timedelta(hours=1),
        )
        return (f"https://{cfg.storage_account}.blob.core.windows.net/"
                f"{cfg.input_container}/{blob_name}?{sas_token}")


class ChatAPIView(APIView):
    """Answer a question over an account's indexed frames (agentic synthesis)."""

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def put(self, request, pk=None, format=None):
        account_id = request.data.get("account_id")
        query_text = request.data.get("query")
        video_id = request.data.get("video_id")

        if not account_id or not query_text:
            return Response({"error": "query and account_id are required"},
                             status=status.HTTP_400_BAD_REQUEST)
        query_text, refusal = _guard_query(query_text)
        if refusal is not None:
            return refusal

        try:
            env = create_session_azure_environment(
                f"account-{account_id}", user_id=request.user.pk
            )
            media = {}
            answer = env.ask(query_text, str(account_id),
                              video_id=str(video_id) if video_id else None, media=media)
        except Exception as exc:  # noqa: BLE001
            logger.exception("chat failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        # Second pass: when the local Qwen VLM (the /baseline-test model) is up, it rewrites
        # the answer to address the question itself, looking at the 3D-map image and the
        # orthomosaic. Any failure keeps the answer above.
        refined = None
        try:
            from core.azure import chat_refine

            refined = chat_refine.refine(query_text, answer, account_id,
                                         video_id=str(video_id) if video_id else None,
                                         image_url=media.get("imageUrl"),
                                         # A measured map answer isn't rewritten either.
                                         from_keyframe_images=bool(media.get("fromKeyframeImages")
                                                                   or media.get("answeredFromMap")
                                                                   or media.get("exactAnswer")))
        except Exception:  # noqa: BLE001
            logger.exception("chat refine failed; keeping the original answer")
        from core.azure.chat_guard import clean_answer

        body = {"text": clean_answer(refined or answer), "imageUrl": media.get("imageUrl"),
                "downloadUrl": None, "refinedBy": "qwen" if refined else "none"}
        if refined:
            body["draftText"] = clean_answer(answer)
        note = _stale_note(query_text, account_id, video_id, media)
        if note:
            body["text"] = f"{body['text']}\n\n{note}"
            body["stale"] = True
        return Response(body, status=status.HTTP_200_OK)


def _stale_note(query_text, account_id, video_id, media):
    """Say so when the answer rests on an out-of-date artifact, instead of using it silently."""
    if not video_id:
        return None
    try:
        from core.azure import chat_tracking

        from . import ledger

        kinds = list(media.get("usedKinds") or [])
        if media.get("answeredFromMap"):
            return ledger.stale_note(account_id, video_id, kinds)  # the map alone
        if media.get("imageUrl"):
            kinds.append("reconstruction")  # the 3D map's heatmap is under the answer
        if chat_tracking.wanted(query_text):
            kinds.append("tracks")  # a vehicle question reads the tracks
        return ledger.stale_note(account_id, video_id, list(dict.fromkeys(kinds)))
    except Exception:  # noqa: BLE001
        logger.exception("stale note failed")
        return None


def _guard_query(query_text):
    """``(cleaned question, None)``, or ``(None, Response)`` when the question is refused.

    Empty or over-long questions get a 400; injection attempts get a normal reply that
    explains what can be asked (``blocked: true``), so the chat shows it as an answer.
    """
    from core.azure import chat_guard

    check = chat_guard.check_query(str(query_text))
    if check.ok:
        return check.text, None
    if check.reason == "injection":
        return None, Response({"text": check.message, "imageUrl": None, "downloadUrl": None,
                               "refinedBy": "none", "blocked": True}, status=status.HTTP_200_OK)
    return None, Response({"error": check.message}, status=status.HTTP_400_BAD_REQUEST)


class BaselineTestAPIView(APIView):
    """Raw ``qwen2.5vl:7b`` (Ollama) answer — a baseline peer of ``chat/``.

    Mirrors :class:`ChatAPIView`'s request (``account_id`` + ``query``, plus an
    optional ``image`` upload) and response shape, but bypasses all DVSA
    agentic/RAG synthesis: the question (and image) go straight to a locally
    hosted ``qwen2.5vl:7b`` via Ollama and only that model's reply is returned.

    This gives a direct, side-by-side baseline for the regular chat endpoint.
    """

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def put(self, request, pk=None, format=None):
        account_id = request.data.get("account_id")
        query_text = request.data.get("query")

        if not account_id or not query_text:
            return Response({"error": "query and account_id are required"},
                             status=status.HTTP_400_BAD_REQUEST)

        query_text, refusal = _guard_query(query_text)
        if refusal is not None:
            return refusal

        image_file = request.FILES.get("image")
        image_bytes = image_file.read() if image_file else None

        try:
            from core.azure.chat_guard import clean_answer
            from core.azure.qwen_ollama import run_ollama_qwen

            cfg = AzureEnvironmentConfig.from_settings()
            answer = run_ollama_qwen(
                cfg.ollama_host, cfg.ollama_qwen_model, query_text, image_bytes
            )
            return Response({"text": clean_answer(answer), "imageUrl": None, "downloadUrl": None},
                             status=status.HTTP_200_OK)
        except Exception as exc:  # noqa: BLE001
            logger.exception("baseline-test failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class CornersAPIView(APIView):
    """Extract the four survey-area corner frames from an account's video.

    A direct tool endpoint that bypasses the query / RAG / agentic path: given
    an account's uploaded video, it runs the corner-extraction routine (see
    :mod:`core.azure.survey_corners`), writes the four frames to a ``corners``
    folder alongside the video's frames in blob storage
    (``{account_id}/images/{video_pk}/corners/{label}.jpg``, overwriting any
    existing ones), and returns a downloadable read-SAS URL for each corner,
    ordered bottom-left -> top-left -> top-right -> bottom-right.

    Request (``IsAuthenticated``): ``account_id`` (required), plus optional
    ``video_id`` (a :class:`VideoEntity` pk) or ``sas_url`` to name the source
    video. Without either, the account's most recent ``VideoEntity`` is used;
    ``video_pk`` defaults to ``0`` when no entity can be resolved.
    """

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def put(self, request, pk=None, format=None):
        account_id = request.data.get("account_id")
        if not account_id:
            return Response({"error": "account_id is required"},
                             status=status.HTTP_400_BAD_REQUEST)

        video_id = request.data.get("video_id")
        sas_url = request.data.get("sas_url")

        entity = None
        if video_id:
            entity = VideoEntity.objects.filter(pk=video_id,
                                                 account_id=account_id).first()
            if entity is None:
                return Response({"error": "video not found"},
                                 status=status.HTTP_404_NOT_FOUND)
        elif not sas_url:
            entity = VideoEntity.objects.filter(
                account_id=account_id).order_by("-created").first()

        source_url = sas_url or (entity.sas_url if entity else None)
        if not source_url:
            return Response({"error": "no video found for account"},
                             status=status.HTTP_404_NOT_FOUND)

        video_pk = entity.pk if entity else 0

        try:
            from core.azure import blob as azure_blob
            from core.azure.survey_corners import extract_corner_frames

            from apps.videos.vehicles import fresh_source_url

            cfg = AzureEnvironmentConfig.from_settings()
            # The SAS stored at upload time expires; re-sign it (as /vggt-slam does).
            video_path = azure_blob.download_blob_to_temp(fresh_source_url(cfg, source_url))
            try:
                frames = extract_corner_frames(video_path)
            finally:
                if os.path.exists(video_path):
                    try:
                        os.remove(video_path)
                    except OSError as exc:
                        logger.info("corners temp cleanup failed: %s", exc)

            corners = []
            for label, jpg_bytes, meta in frames:
                blob_name = f"{account_id}/images/{video_pk}/corners/{label}.jpg"
                download_url = azure_blob.put_blob_and_sas(cfg, blob_name, jpg_bytes)
                corners.append({"label": label, "downloadUrl": download_url, **meta})
            from . import ledger  # noqa: PLC0415

            ledger.record(account_id, video_pk, "corners", f"{account_id}/images/{video_pk}/corners/",
                          producer="corners", items=len(corners))

            return Response({"account_id": str(account_id), "video_pk": video_pk,
                              "count": len(corners), "corners": corners},
                             status=status.HTTP_200_OK)
        except Exception as exc:  # noqa: BLE001
            logger.exception("corners extraction failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class FrameExtractAPIView(APIView):
    """Extract salient/stride JPEG frames from an account's video.

    A direct tool endpoint (peer of :class:`CornersAPIView`) that bypasses the
    query / RAG / agentic path. It writes frames into the *existing* ingestion
    blob layout (``{account_id}/images/{video_id}/frame{N}.jpg``, contiguous
    ``N`` from 0) and returns a **paginated** list of freshly minted read-only
    SAS URLs. Frame source, in order: already-uploaded frames (idempotent
    re-mint, no decode), else Azure Video Indexer key frames when configured,
    else a time stride (``stride`` seconds, default 10).

    Because frames land in the shared layout with contiguous numbering, the
    ingestion pipeline's ``get_uploaded_frames`` sees them and skips its own
    full-frame dump.

    Request (``IsAuthenticated``): ``account_id`` (required); optional
    ``video_id`` (a :class:`VideoEntity` pk) or ``video_sas_url``/``sas_url``;
    ``stride`` seconds; ``page``/``page_size`` (body or query params).
    """

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    def post(self, request, format=None):
        serializer = FrameExtractRequestSerializer(data=request.data)
        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        account_id = serializer.validated_data["account_id"]
        video_id = serializer.validated_data.get("video_id")
        source_sas = serializer.resolved_sas_url()
        stride = float(serializer.validated_data.get("stride") or 10.0)

        entity = None
        if video_id:
            entity = VideoEntity.objects.filter(pk=video_id,
                                                account_id=account_id).first()
            if entity is None:
                return Response({"error": "video not found"},
                                status=status.HTTP_404_NOT_FOUND)
        elif not source_sas:
            entity = VideoEntity.objects.filter(
                account_id=account_id).order_by("-created").first()

        source_url = source_sas or (entity.sas_url if entity else None)
        if not source_url:
            return Response({"error": "no video found for account"},
                            status=status.HTTP_404_NOT_FOUND)

        video_pk = entity.pk if entity else 0
        # Blob-path segment: the VideoEntity pk, or omitted when only a raw SAS.
        path_segment = entity.pk if entity else None

        try:
            from apps.videos import frame_extract

            cfg = AzureEnvironmentConfig.from_settings()
            source, frames = frame_extract.extract_frames(
                cfg, source_url, account_id=str(account_id),
                video_id=path_segment, stride_seconds=stride)

            if entity is not None:
                self._sync_image_entities(entity, str(account_id), source_url, frames)

            paginator = StandardResultsSetPagination()
            self._inject_body_page_params(request)
            page = paginator.paginate_queryset(frames, request, view=self)
            items = FrameResultSerializer(page or [], many=True).data
            return Response({
                "account_id": str(account_id),
                "video_pk": video_pk,
                "source": source,
                "count": paginator.page.paginator.count,
                "next": paginator.get_next_link(),
                "previous": paginator.get_previous_link(),
                "results": items,
            }, status=status.HTTP_200_OK)
        except Exception as exc:  # noqa: BLE001
            logger.exception("frame extraction failed")
            return Response({"error": str(exc)},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    @staticmethod
    def _inject_body_page_params(request):
        """Let ``page``/``page_size`` arrive in the JSON body too, not only the
        query string (DRF pagination reads them from ``query_params``)."""
        q = request._request.GET.copy()
        for key in ("page", "page_size"):
            val = request.data.get(key)
            if key not in q and val not in (None, ""):
                q[key] = str(val)
        request._request.GET = q

    @staticmethod
    def _sync_image_entities(entity, account_id, source_url, frames):
        """Persist one :class:`ImageEntity` per frame (best-effort, idempotent)."""
        try:
            if entity.images.count() == len(frames):
                return
            entity.images.all().delete()
            rows = []
            for frame in frames:
                t = frame.get("t")
                ts = None
                if isinstance(t, (int, float)) and 0 <= t < 86400:
                    ts = (datetime.datetime.min + datetime.timedelta(seconds=float(t))).time()
                rows.append(ImageEntity(
                    video=entity, account_id=account_id,
                    index_name=(entity.index_name or ""), video_url=source_url,
                    sas_url=frame["sas_url"], timestamp=ts, status="extracted",
                ))
            ImageEntity.objects.bulk_create(rows)
        except Exception as exc:  # noqa: BLE001
            logger.warning("frame ImageEntity persistence skipped: %s", exc)


def _optional_float(data, name):
    """Parse an optional float field; raises ``ValueError`` with a client-facing message."""
    value = data.get(name)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number") from None


class VehicleTrackingAPIView(APIView):
    """Track vehicles in an account's video and return an annotated MP4 (read-SAS URL).

    A direct tool endpoint like :class:`CornersAPIView`, bypassing the RAG/agent path. The
    pipeline (:mod:`core.vehicles`) detects cars/trucks/buses/motorcycles/bicycles (COCO YOLO),
    compensates drone motion, tracks each vehicle with a persistent ID and labels it MOVING /
    STATIONARY / UNKNOWN, then renders boxes, IDs, trails and a counts panel on every frame.
    Output blobs (see :mod:`apps.videos.vehicles`)::

        {account_id}/images/{video_pk}/vehicles/vehicles_tracked.mp4
        {account_id}/images/{video_pk}/vehicles/vehicles_tracking.json

    ``PUT`` (``IsAuthenticated``, synchronous; takes about 2-3x the processed video duration on a
    GPU): ``account_id`` and ``video_id`` (a :class:`VideoEntity` pk) are required. Optional:
    ``force`` regenerate even if a result exists; ``start_s``/``end_s`` process only that range
    (stored under a range-specific name). Responses: ``200`` ``{state: "completed", downloadUrl,
    reportUrl, summary?, cached}``; ``400`` bad input; ``404`` video not found; ``409`` another
    run is in progress; ``503`` detector runtime unavailable; ``500`` other failure.

    ``GET`` ``?account_id=&video_id=[&start_s=&end_s=]`` returns ``{state: "completed" | "none"}``
    with fresh SAS URLs when the result exists.
    """

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    @staticmethod
    def _resolve(data):
        """Return ``(entity, start_s, end_s, error_response)``."""
        account_id, video_id = data.get("account_id"), data.get("video_id")
        if not account_id:
            return None, None, None, Response({"error": "account_id is required"},
                                              status=status.HTTP_400_BAD_REQUEST)
        if not video_id:
            return None, None, None, Response({"error": "video_id is required"},
                                              status=status.HTTP_400_BAD_REQUEST)
        try:
            start_s, end_s = _optional_float(data, "start_s"), _optional_float(data, "end_s")
        except ValueError as exc:
            return None, None, None, Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        if (start_s is not None and start_s < 0) or (
                end_s is not None and end_s <= (start_s or 0.0)):
            return None, None, None, Response({"error": "require 0 <= start_s < end_s"},
                                              status=status.HTTP_400_BAD_REQUEST)
        entity = None
        if str(video_id).isdigit():
            entity = VideoEntity.objects.filter(pk=video_id, account_id=account_id).first()
        if entity is None or not entity.sas_url:
            return None, None, None, Response({"error": "video not found"}, status=status.HTTP_404_NOT_FOUND)
        return entity, start_s, end_s, None

    def put(self, request, pk=None, format=None):
        entity, start_s, end_s, error = self._resolve(request.data)
        if error is not None:
            return error
        from . import vehicles

        account_id = str(request.data.get("account_id"))
        try:
            result = vehicles.track_vehicles(account_id, entity.pk, entity.sas_url,
                                             force=vehicles._truthy(request.data.get("force")),
                                             start_s=start_s, end_s=end_s)
        except Exception as exc:  # noqa: BLE001
            logger.exception("vehicle tracking request failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        body = {"account_id": account_id, "video_pk": entity.pk, **result}
        state = result.get("state")
        if state == vehicles.COMPLETED:
            return Response(body, status=status.HTTP_200_OK)
        if state == vehicles.BUSY:
            return Response(body, status=status.HTTP_409_CONFLICT)
        code = (status.HTTP_503_SERVICE_UNAVAILABLE if result.get("unavailable")
                else status.HTTP_500_INTERNAL_SERVER_ERROR)
        return Response(body, status=code)

    def get(self, request, pk=None, format=None):
        entity, start_s, end_s, error = self._resolve(request.query_params)
        if error is not None:
            return error
        from . import vehicles

        account_id = str(request.query_params.get("account_id"))
        result = vehicles.existing_result(account_id, entity.pk, start_s, end_s) or {"state": vehicles.NONE}
        return Response({"account_id": account_id, "video_pk": entity.pk, **result}, status=status.HTTP_200_OK)


def _truthy(value) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


class OrthomosaicAPIView(APIView):
    """Build an (unreferenced) orthomosaic from an account's video with OpenDroneMap.

    A direct tool endpoint like :class:`CornersAPIView`, bypassing the RAG/agent path. The
    pipeline (see :mod:`core.azure.orthomosaic`, ported from ``generate_orthomosaic.py``)
    takes minutes and needs Docker with the ODM image, so by default the work runs in a
    background job and the result is written to the shared frame layout::

        {account_id}/images/{video_pk}/orthomosaic.jpg

    ``PUT`` (``IsAuthenticated``): ``account_id`` (required) plus optional ``video_id`` (a
    :class:`VideoEntity` pk) or ``sas_url``; without either the account's most recent video is
    used. Returns ``200`` with a read-SAS ``downloadUrl`` when the orthomosaic already exists,
    otherwise ``202`` with the job state. Options: ``force`` regenerate even if it exists;
    ``wait`` run inline and return the finished result (``200``) or the failure (``500``/``503``).

    ``flight_log`` (multipart file, optional): the drone's DJI flight record
    (``DJIFlightRecord_*.txt``, format versions 6 to 12). It is stored with the video and the
    orthomosaic is rebuilt with each frame's GPS position (and, for a forward-tilted camera,
    masks that drop the distant part of each frame). This needs the video's ``/vggt-slam``
    reconstruction with the ``slam`` engine, which places the video within the flight. Without
    it, or when the record does not match the video, OpenDroneMap runs alone as before; the
    state says which (``priors``: ``flight-record`` | ``none``, with ``priorsReason``).

    ``GET`` ``?account_id=&video_id=`` returns the state: ``none | queued | running |
    completed | failed`` (+ ``downloadUrl`` when completed, ``reason`` when failed). A failed
    job never affects the rest of the API.
    """

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    @staticmethod
    def _resolve(data):
        """Return ``(entity, source_url, video_pk, error_response)``."""
        account_id = data.get("account_id")
        if not account_id:
            return None, None, None, Response({"error": "account_id is required"},
                                              status=status.HTTP_400_BAD_REQUEST)
        video_id, sas_url = data.get("video_id"), data.get("sas_url")
        entity = None
        if video_id:
            entity = VideoEntity.objects.filter(pk=video_id, account_id=account_id).first()
            if entity is None:
                return None, None, None, Response({"error": "video not found"},
                                                  status=status.HTTP_404_NOT_FOUND)
        elif not sas_url:
            entity = VideoEntity.objects.filter(account_id=account_id).order_by("-created").first()
        source_url = sas_url or (entity.sas_url if entity else None)
        if not source_url:
            return None, None, None, Response({"error": "no video found for account"},
                                              status=status.HTTP_404_NOT_FOUND)
        return entity, source_url, (entity.pk if entity else 0), None

    MAX_FLIGHT_LOG_BYTES = 64 * 1024 * 1024

    def _store_flight_log(self, account_id, video_pk, log_file):
        """Validate and store an uploaded flight record; an error ``Response`` or ``None``."""
        from core.azure import dji_flight_log  # noqa: PLC0415

        from . import orthomosaic_priors  # noqa: PLC0415

        if not video_pk:
            return Response({"error": "flight_log needs a video_id"}, status=status.HTTP_400_BAD_REQUEST)
        if log_file.size > self.MAX_FLIGHT_LOG_BYTES:
            return Response({"error": "flight_log is larger than 64 MB"}, status=status.HTTP_400_BAD_REQUEST)
        raw = log_file.read()
        try:
            fixes = len(dji_flight_log.track(raw)["fixes"])
        except dji_flight_log.FlightLogError as exc:
            return Response({"error": f"flight_log: {exc}"}, status=status.HTTP_400_BAD_REQUEST)
        try:
            from core.azure import blob as azure_blob  # noqa: PLC0415

            config = AzureEnvironmentConfig.from_settings()
            azure_blob.service_client(config).get_container_client(config.input_container).get_blob_client(
                orthomosaic_priors.flight_log_blob_name(account_id, video_pk)).upload_blob(raw, overwrite=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("flight log upload for video %s failed: %s", video_pk, exc)
            return Response({"error": "the flight record could not be stored"},
                            status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        logger.info("flight log for video %s stored (%d GPS fixes)", video_pk, fixes)
        from . import ledger  # noqa: PLC0415

        ledger.record(account_id, video_pk, "flight_log", orthomosaic_priors.flight_log_blob_name(account_id, video_pk),
                      producer="orthomosaic", items=fixes, size_bytes=len(raw))
        return None

    def put(self, request, pk=None, format=None):
        entity, source_url, video_pk, error = self._resolve(request.data)
        if error is not None:
            return error
        account_id = str(request.data.get("account_id"))
        from . import orthomosaic_jobs

        force = _truthy(request.data.get("force"))
        log_file = request.FILES.get("flight_log")
        if log_file is not None:
            error = self._store_flight_log(account_id, video_pk, log_file)
            if error is not None:
                return error
            force = True  # new positions: rebuild
        try:
            result = orthomosaic_jobs.start_job(
                account_id, video_pk, source_url,
                force=force, wait=_truthy(request.data.get("wait")))
        except Exception as exc:  # noqa: BLE001
            logger.exception("orthomosaic request failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        body = {"account_id": account_id, "video_pk": video_pk, **result}
        state = result.get("state")
        if state == orthomosaic_jobs.COMPLETED:
            return Response(body, status=status.HTTP_200_OK)
        if state == orthomosaic_jobs.FAILED:
            code = (status.HTTP_503_SERVICE_UNAVAILABLE if result.get("unavailable")
                    else status.HTTP_500_INTERNAL_SERVER_ERROR)
            return Response(body, status=code)
        return Response(body, status=status.HTTP_202_ACCEPTED)

    def get(self, request, pk=None, format=None):
        data = request.query_params
        account_id, video_id = data.get("account_id"), data.get("video_id")
        if not account_id:
            return Response({"error": "account_id is required"}, status=status.HTTP_400_BAD_REQUEST)
        if not video_id:
            entity = VideoEntity.objects.filter(account_id=account_id).order_by("-created").first()
            video_id = entity.pk if entity else None
        if not video_id:
            return Response({"error": "no video found for account"}, status=status.HTTP_404_NOT_FOUND)
        from . import orthomosaic_jobs

        return Response({"account_id": str(account_id), "video_pk": int(video_id),
                         **orthomosaic_jobs.status(account_id, video_id)}, status=status.HTTP_200_OK)


class VggtSlamAPIView(APIView):
    """3D reconstruction + open-vocabulary semantic map of an account's video (VGGT pipeline).

    A direct tool endpoint like :class:`VehicleTrackingAPIView`. Runs the pipeline of
    VGGT-SLAM-2-semantic.docx (see :mod:`apps.videos.vggt_slam`): keyframes -> survey-area corner
    frames (as :class:`CornersAPIView`, in its ``corners/`` folder, reused when present) -> one-pass VGGT
    reconstruction -> approximate orthomosaic + occupancy grid -> dense CLIP features -> voxel
    fusion -> floor plane / navigation grid / map exports -> optional text queries. It takes
    minutes on a GPU, so it runs as a background job with per-stage checkpoints under::

        {account_id}/images/{video_pk}/vggt/

    ``PUT`` (``IsAuthenticated``): ``account_id`` and ``video_id`` (a :class:`VideoEntity` pk) are
    required. Optional: ``voxel_size`` (fusion voxel edge, default ``DVSA_VGGT_VOXEL_SIZE``; 0.004
    is finer and much slower), ``queries`` (search terms, list or comma-separated), ``force``
    (start over), ``wait`` (run inline). Responses: ``200`` everything requested is already done
    (``urls`` holds fresh read-SAS links) or ``wait`` finished; ``202`` job queued/running;
    ``400`` bad input; ``404`` video not found; ``503`` disabled (``VGGT_ALLOWED``) or runtime
    missing; ``500`` failure.

    ``GET`` ``?account_id=&video_id=`` returns ``{state, stage?, stages, params, upstream,
    lineage, urls}``; ``state`` is ``none | queued | running | completed | failed``.

    With ``queries``, each term's result has ``matches`` (3D map heatmap frames) and, once the
    ``frame_features`` stage exists, ``frame_matches`` (keyframes ranked by the dot product of
    their whole-frame CLIP vector with the term) and ``tag_matches`` (every keyframe whose stored
    aerial tags match the term literally, even a single frame).
    """

    parser_classes = [MultiPartParser, FormParser, JSONParser]
    permission_classes = [permissions.IsAuthenticated, IsAccountOwner]

    @staticmethod
    def _queries(data):
        raw = data.getlist("queries") if hasattr(data, "getlist") else data.get("queries")
        if raw in (None, "", []):
            return []
        items = raw if isinstance(raw, (list, tuple)) else [raw]
        if len(items) == 1 and isinstance(items[0], str):
            items = items[0].split(",")
        queries = []
        for item in items:
            if not isinstance(item, str):
                raise ValueError("queries must be strings")
            q = item.strip()
            if not q:
                continue
            if len(q) > 100:
                raise ValueError("each query must be at most 100 characters")
            if q not in queries:
                queries.append(q)
        limit = int(getattr(settings, "DVSA_VGGT_MAX_QUERIES", 5) or 5)
        if len(queries) > limit:
            raise ValueError(f"at most {limit} queries per request")
        return queries

    @staticmethod
    def _entity(account_id, video_id):
        if not account_id:
            return None, Response({"error": "account_id is required"}, status=status.HTTP_400_BAD_REQUEST)
        if not video_id:
            return None, Response({"error": "video_id is required"}, status=status.HTTP_400_BAD_REQUEST)
        entity = None
        if str(video_id).isdigit():
            entity = VideoEntity.objects.filter(pk=video_id, account_id=account_id).first()
        if entity is None or not entity.sas_url:
            return None, Response({"error": "video not found"}, status=status.HTTP_404_NOT_FOUND)
        return entity, None

    def put(self, request, pk=None, format=None):
        data = request.data
        account_id = data.get("account_id")
        entity, error = self._entity(account_id, data.get("video_id"))
        if error is not None:
            return error
        try:
            voxel_size = _optional_float(data, "voxel_size")
            queries = self._queries(data)
        except ValueError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)
        if voxel_size is not None and not 0.001 <= voxel_size <= 1.0:
            return Response({"error": "voxel_size must be between 0.001 and 1.0"},
                            status=status.HTTP_400_BAD_REQUEST)
        from . import vggt_slam

        account_id = str(account_id)
        body = {"account_id": account_id, "video_pk": entity.pk}
        force = _truthy(data.get("force"))
        if queries and not force:
            searched = self._search(account_id, entity.pk, voxel_size, queries, body)
            if searched is not None:
                return searched
        reason = vggt_slam.unavailable_reason()
        if reason:
            return Response({**body, "state": vggt_slam.FAILED, "unavailable": True, "reason": reason},
                            status=status.HTTP_503_SERVICE_UNAVAILABLE)
        try:
            result = vggt_slam.start_job(account_id, entity.pk, entity.sas_url, voxel_size=voxel_size,
                                         queries=queries, force=force, wait=_truthy(data.get("wait")))
        except Exception as exc:  # noqa: BLE001
            logger.exception("vggt-slam request failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

        body.update(result)
        state = result.get("state")
        if state == vggt_slam.COMPLETED:
            return Response(body, status=status.HTTP_200_OK)
        if state == vggt_slam.FAILED:
            code = (status.HTTP_503_SERVICE_UNAVAILABLE if result.get("unavailable")
                    else status.HTTP_500_INTERNAL_SERVER_ERROR)
            return Response(body, status=code)
        return Response(body, status=status.HTTP_202_ACCEPTED)

    @staticmethod
    def _search(account_id, video_pk, voxel_size, queries, body):
        """Answer ``queries`` straight from a finished reconstruction, or ``None`` to run the job.

        Re-entrant: it never takes the per-video job lock and does not need Azure AI Search.
        Stored results come back even when the GPU stack is missing; new terms run now and are
        stored. ``200`` when every term finished, ``202`` while one still runs, ``503`` when no
        term could be served.
        """
        from . import vggt_slam

        try:
            config = vggt_slam.AzureEnvironmentConfig.from_settings()
            manifest = vggt_slam.load_manifest(config, account_id, video_pk)
        except Exception as exc:  # noqa: BLE001
            logger.info("vggt-slam search lookup failed: %s", exc)
            return None
        if vggt_slam.search_ready(manifest):
            return None
        stored_voxel = (manifest.get("params") or {}).get("voxel_size")
        if voxel_size is not None and stored_voxel is not None and float(voxel_size) != float(stored_voxel):
            return None  # a different reconstruction was asked for: run the job
        results = vggt_slam.search(account_id, video_pk, queries, config=config)
        states = {r.get("state") for r in results.values()}
        payload = {**body, **vggt_slam.status(account_id, video_pk, config), "queries": results}
        if states <= {"unavailable", vggt_slam.FAILED} and "unavailable" in states:
            return Response({**payload, "unavailable": True}, status=status.HTTP_503_SERVICE_UNAVAILABLE)
        code = status.HTTP_202_ACCEPTED if vggt_slam.RUNNING in states else status.HTTP_200_OK
        return Response(payload, status=code)

    def get(self, request, pk=None, format=None):
        data = request.query_params
        entity, error = self._entity(data.get("account_id"), data.get("video_id"))
        if error is not None:
            return error
        from . import vggt_slam

        account_id = str(data.get("account_id"))
        return Response({"account_id": account_id, "video_pk": entity.pk,
                         **vggt_slam.status(account_id, entity.pk)}, status=status.HTTP_200_OK)
