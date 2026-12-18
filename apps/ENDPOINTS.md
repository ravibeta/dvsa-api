# Endpoints by app folder

These tables list every route declared in an `apps/<folder>/urls.py`, read from `main` (merge of #40, `0a59905`). `config/urls_api.py` mounts each folder's routes under `/api/v1/`, using the prefix shown in each heading. The access levels are:

- **JWT**: signed-in user (`IsAuthenticated`).
- **Owner**: also checks that any `account_id` sent belongs to the caller (`IsAccountOwner`). A mismatch returns 403, and another user's record returns 404.
- **Public**: no sign-in needed.

## Summary

| Folder | Mounted at | Routes | Capability |
|---|---|---|---|
| `users` | `/api/v1/users/` | 5 | Sign-in (JWT), registration and profile |
| `videos` | `/api/v1/videos/` | 13 + router | Video records, upload, chat Q&A and the direct vision tools (corners, frames, vehicles, orthomosaic, 3D map) |
| `analytics` | `/api/v1/analytics/` | 4 | Vision-routine catalogue, and queued analysis runs with their results |
| `media` | `/api/v1/media/` | 6 | Direct-to-cloud uploads: write-only upload URL, completion and storage events |
| `jobs` | `/api/v1/jobs/` | 4 | Background job queue: start, list/sync, cancel and retry |
| `notifications` | `/api/v1/webhooks/` | 4 | Webhook subscriptions, signed test pings and delivery history |
| `observability` | `/api/v1/observability/` | 3 | Event ingest/list, aggregation and agent roll-up summaries |
| `storage` | `/api/v1/storage/` | 1 | Per-session Azure environment setup and teardown |

## users: identity and sign-in

| Method | Path | Access | Capability |
|---|---|---|---|
| POST | `/api/v1/users/token/` | Public | Exchange email and password for an access/refresh JWT pair |
| POST | `/api/v1/users/token/refresh/` | Public | Get a new access token from a refresh token |
| POST | `/api/v1/users/register/` | Public | Create an account |
| GET | `/api/v1/users/profile/` | JWT | Return the signed-in user's profile; the user id is the `account_id` |
| PUT, PATCH | `/api/v1/users/profile/update/` | JWT | Update the profile |

## videos: video records, Q&A and direct vision tools

| Method | Path | Access | Capability |
|---|---|---|---|
| GET, POST | `/api/v1/videos/` | JWT | List or create the caller's video records |
| GET, PUT, PATCH, DELETE | `/api/v1/videos/<pk>/` | JWT; writes only by the owner | Read, update or delete one video record |
| POST | `/api/v1/videos/<pk>/process/` | JWT | Start processing a video record |
| POST | `/api/v1/videos/upload-video/` | Owner | Upload an MP4 (multipart) to the account's container and register a VideoEntity, which starts ingestion and indexing |
| PUT | `/api/v1/videos/chat/` | Owner | Answer a question about the account's video. Grounded on indexed frames, with the 3D map as a fallback when search is offline (heatmap and keyframe time). When the `baseline-test` Qwen model is up, it rewrites the answer to address the question, looking at the heatmap and the orthomosaic (`refinedBy: "qwen"`, original in `draftText`). Questions over 500 characters get a 400; injection attempts get a refusal with `blocked: true`. Links, markup and credentials are removed from answers. |
| PUT | `/api/v1/videos/baseline-test/` | Owner | Raw `qwen2.5vl:7b` (Ollama) answer with the same request shape as chat, for side-by-side comparison |
| PUT | `/api/v1/videos/corners/` | Owner | Find the four survey-area corner frames, from SRT GPS when available, otherwise from ORB feature geometry |
| POST | `/api/v1/videos/extract-frames/` | Owner | Extract salient or every-Nth (`stride`) frames into the shared blob layout; returns pages of frames |
| PUT, GET | `/api/v1/videos/vehicles/` | Owner | Detect and track vehicles (YOLO + SORT, moving vs stationary) into an annotated MP4. PUT starts the job, GET polls and returns a read link. |
| PUT, GET | `/api/v1/videos/orthomosaic/` | Owner | Build an orthomosaic with OpenDroneMap. PUT starts the job, GET polls. An optional `flight_log` file (DJI flight record, versions 6 to 12) gives each frame its GPS position, placed in the flight using the video's `slam` 3D reconstruction; without one, OpenDroneMap runs alone (`priors`/`priorsReason` say which). |
| PUT, GET | `/api/v1/videos/vggt-slam/` | Owner | VGGT 3D reconstruction with a CLIP semantic map, occupancy grid, 2D orthomosaic with flight path, and open-vocabulary search. Stages are resumable. PUT starts or runs a search, GET polls. |
| GET, POST | `/api/v1/videos/video-entities/` | Owner | List the caller's VideoEntity rows (requires `?account_id=`), or create one |
| GET, PUT, PATCH, DELETE | `/api/v1/videos/video-entities/<pk>/` | Owner | One VideoEntity; another account's row returns 404 |

## analytics: vision routines

| Method | Path | Access | Capability |
|---|---|---|---|
| GET | `/api/v1/analytics/` | JWT | List the caller's analyses |
| GET | `/api/v1/analytics/routines/` | JWT | List the available vision routines and their metadata |
| POST | `/api/v1/analytics/videos/<video_id>/run/` | JWT | Queue a routine run on one of the caller's videos |
| GET | `/api/v1/analytics/<pk>/` | JWT | One analysis and its results |

## media: direct-to-cloud uploads

| Method | Path | Access | Capability |
|---|---|---|---|
| GET | `/api/v1/media/` | JWT | List the caller's media assets |
| POST | `/api/v1/media/upload-destination/` | JWT | Step 1: create a PENDING asset and return a write-only upload URL. An `Idempotency-Key` header makes retries return the same asset. |
| POST | `/api/v1/media/events/<provider>/` | Public, needs `?token=` | Storage "object created" push (Azure Event Grid `BlobCreated`); completes the matching PENDING asset |
| GET | `/api/v1/media/<uuid>/` | JWT | One media asset |
| POST | `/api/v1/media/<uuid>/upload-destination/` | JWT | Re-issue an expired upload URL for a PENDING asset |
| POST | `/api/v1/media/<uuid>/complete/` | JWT | Step 2: verify the upload and mark it UPLOADED. Videos return 202 and queue a job (default `EXTRACT_FRAMES`); sidecars (`.srt`, `.json`) return 200. |

## jobs: background job queue

| Method | Path | Access | Capability |
|---|---|---|---|
| GET, POST | `/api/v1/jobs/` | JWT | GET lists jobs, paginated and filterable by `status`, `job_type`, `media_id` and `updated_after`, for incremental sync. POST starts a job. |
| GET | `/api/v1/jobs/<uuid>/` | JWT | One job's status and result |
| POST | `/api/v1/jobs/<uuid>/cancel/` | JWT | Cancel a job |
| POST | `/api/v1/jobs/<uuid>/retry/` | JWT | Retry a failed job |

## notifications: webhooks

| Method | Path | Access | Capability |
|---|---|---|---|
| GET, POST | `/api/v1/webhooks/` | JWT | List subscriptions, or create one; the signing `secret_key` is shown once |
| GET, PUT, PATCH, DELETE | `/api/v1/webhooks/<uuid>/` | JWT | Read, update or delete a subscription |
| POST | `/api/v1/webhooks/<uuid>/test/` | JWT | Queue a signed (HMAC) `ping` delivery |
| GET | `/api/v1/webhooks/<uuid>/deliveries/` | JWT | Delivery attempts and their outcomes |

## observability: events and summaries

| Method | Path | Access | Capability |
|---|---|---|---|
| GET, POST | `/api/v1/observability/events/` | JWT | List raw commentary events, or add custom ones |
| GET | `/api/v1/observability/events/aggregate/` | JWT | Aggregate events at query time (e.g. `group_by=source`) |
| POST | `/api/v1/observability/agents/summarize/` | JWT | Roll low-level events (by `video_id` and/or `trace_id`) up into one semantic event, using an agent |

## storage: Azure session

| Method | Path | Access | Capability |
|---|---|---|---|
| POST, DELETE | `/api/v1/storage/azure-session/` | JWT | POST provisions or attaches to the session's Azure resources and returns a summary. DELETE tears them down. |

`storage/views.py` also defines `StorageViewSet` (read-only, admin), but no `urls.py` routes it.

## Routes outside `apps/`

`config/urls.py` also mounts these outside the app folders:

- `admin/`: Django admin.
- `api/reasoning/foundry/`: Azure Foundry reasoning sessions.
- `api/reasoning/`: pluggable reasoning models.
- `api/mcp/`: multi-agent control plane, enabled with `ENABLE_MCP`.
- `api/schema/`, `api/docs/` and `api/redoc/`: OpenAPI schema, Swagger UI and ReDoc.
