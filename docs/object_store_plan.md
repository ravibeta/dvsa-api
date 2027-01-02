# Object store plan: closing the BriefCam gaps

Sources, both in the workspace root:

- **`BriefCam4DVSA-API.pdf`** ("What BriefCam Knows That DVSA-API Doesn't Yet", 19 Dec 2026): nine gaps and the order to close them in.
- **`BriefCamQueries4DVSA-API.pdf`**: 97 questions BriefCam answers on recorded video. Queries 1–18 come from documented customer cases; 19–97 are normalized examples or research extensions.

The essay's advice is to build in order, one additive pull request per step, because almost every feature reads from one foundation: **a store of every tracked object, with ground coordinates, that a query can filter**. This document plans the first PR in detail and the later ones in outline. The owner's decisions on scope are recorded in §5. Section 4 then checks the plan against the 97 queries.

---

## 1. What exists today (main at `b605bad`)

| Piece | Where | Relevance |
|---|---|---|
| Camera-motion compensation | `core/vehicles/motion.py`, `H_cur_to_ref` per frame | Ground-relative positions in first-frame coordinates; computed, then thrown away |
| Vehicle tracks | `core/vehicles/pipeline.py` → `vehicles_tracking.json` | Per-track class, times, state durations, speeds, `trajectory_ref_px` at `trajectory_hz`. No boxes, no colours, no query |
| Moving / stationary | `core/vehicles/activity.py` | Per-frame state per track, with hysteresis |
| Detector classes | `core/vehicles/detector.py`, `DetectorConfig.classes` | Vehicles only by default; configurable (COCO also has `person`, `boat`) |
| Dominant colours | `apps/analytics/routines/histograms.py`, `dominant_colors()` | From PR #1 |
| Image registration | ORB + RANSAC in `core/azure/survey_corners.py`, `synth_screen.py`, the orthomosaic choice (#43/#44) | Reusable to place keyframes on the orthomosaic |
| Geometry | `shapely==2.1.1` in `requirements/base.txt` | Polygons, lines, Fréchet/Hausdorff distance |
| Vectors | pgvector service in `docker-compose.vggt.yml` (#47) | For appearance embeddings later |
| Alert delivery | `apps/notifications/events.py`, `alert.detection_triggered`; signed webhooks + WebSocket (#34) | Nothing fires it yet |
| Chat over tracks | `core/azure/chat_tracking.py` (#47) | Summarizes the JSON report for Qwen |

The dev and test databases are SQLite, so filters are written in the Django ORM plus Python and shapely, not PostGIS.

---

## 2. This PR: the object store, scene filters and heatmaps (essay §1–§3)

Branch `feat/object-store`. By the owner's decision, the essay's first two steps (the object store, then scene filters and heatmaps) ship together as one PR.

### 2.1 Models

The new migration goes in `apps/videos/migrations/` and only adds tables.

**`ObjectTrack`**: one row per tracked object per video.

| Field | Notes |
|---|---|
| `account_id`, `video` (FK `VideoEntity`, nullable), `upload` (FK `Video`, nullable), `source` (`vehicles` or `sort`), `track_no` | Exactly one of `video` / `upload` is set (check constraint). Unique on `(video, upload, source, track_no)` |
| `object_class` | `car`, `truck`, `bus`, `motorcycle`, `bicycle` (later `person`, `boat`) |
| `first_t`, `last_t`, `duration_s` | Seconds into the video |
| `recorded_at` | Absolute start time of the recording, from the video's `creation_time` tag (drones write it) when present, else the upload time. The flight record has no absolute clock. Needed for "in the days before" and "earliest / latest appearance" |
| `dominant_state` and `moving_s`, `stationary_s` | From `activity.py` |
| `longest_stop_s`, `stops` (JSON list of `[start, end]`) | Stationary segments, for dwell queries (Q29, Q56) |
| `heading_deg`, `net_displacement_bl`, `path_length_bl` | Mean direction of travel on the ground, for direction queries (Q31, Q36, Q94) |
| `size_bl_px`, `size_m` (nullable) | Body length in reference pixels; metres once altitude is known (Q47) |
| `mean_speed_bl_s`, `max_speed_bl_s` (+ `_m_s`, nullable) | For speed ranking (Q32, Q33) |
| `colors` (JSON: top-3 hex + share), `color_name` | Coarse named colour ("red", "white"...) from the clearest crop |
| `thumbnail_blob` | `{acct}/images/{vid}/vehicles/thumbs/track_NNN.jpg` |
| `ref_bbox`, `map_bbox` (min/max x/y) | Fast rectangular prefilter for area queries |
| `quality` (JSON) | Observed fraction, interruptions, mean confidence, `map_registered`, `ground_compensated` |

**`TrackPoint`**: one row per sighting at the processed frame rate.

| Field | Notes |
|---|---|
| `track` (FK), `t` | Indexed `(track, t)` |
| `box` | `x1, y1, x2, y2` in the frame |
| `ref_x`, `ref_y` | Ground position in first-frame coordinates (always present; frame pixels for `sort` tracks, see §2.3) |
| `map_x`, `map_y` (nullable) | Position on the stored orthomosaic, when the frame could be registered |
| `state` | `MOVING`, `STATIONARY` or `UNKNOWN` at that moment |
| `speed_bl_s` (nullable) | |

### 2.2 Vehicle pipeline writes the store

These changes add to `core/vehicles/pipeline.py`; the JSON report and the MP4 stay exactly as they are.

- Keep each sighting's frame box, ground point, state and speed while tracking, instead of discarding them.
- Per track, crop the clearest sighting (largest, most confident box, away from the frame edge):
  - Run `dominant_colors()` on the crop to get `colors` and `color_name`.
  - Upload the crop as the thumbnail.
- Derive stops, heading, path length and size from the ground points.
- A new `apps/videos/object_store.py` writes the tracks and points in bulk after a run finishes. A re-run replaces that video's rows. Only whole-video runs write the store; a `start_s`/`end_s` clip run leaves it as it is.

### 2.3 The generic tracker writes the store too

The SORT tracker (`apps/analytics/routines/tracking.py`, #24) runs as the `trajectory_reconstruction` routine inside an `Analysis`, which belongs to the older `Video` upload model (owned by a user), not to an account's `VideoEntity`. So:

- After `run_video_analysis` saves its results, if `trajectory_reconstruction` ran, `apps/videos/object_store.py` writes its trajectories with `source="sort"` and `upload=analysis.video`. A re-run replaces that upload's `sort` rows. A failure to write is logged and never fails the analysis.
- Class comes from the routine's `label` (`object` when it ran on colour segmentation).
- The SORT tracker has no camera-motion compensation, so its `ref_x`, `ref_y` are frame pixels, and the track has `quality.ground_compensated = false`. Heading, stops and area filters are still computed, and responses flag that the positions move with the camera. No orthomosaic registration for uploads.
- States and stops come from each sighting's speed over about 1 s (under 0.15 body lengths/s is stationary); colours and thumbnails from the clearest box, as for vehicles, stored under `uploads/{upload_id}/objects/thumbs/`.
- `/objects/` accepts `upload_id` (owner must be the requesting user) as an alternative to `account_id`.

### 2.4 Placing points on the orthomosaic

A new module, `core/objects/georef.py`:

- Match keyframes to the stored orthomosaic (ODM `orthomosaic.jpg`, else the VGGT top-down map) with ORB + RANSAC. Combined with `H_cur_to_ref`, that gives `map_x`, `map_y` for every point.
- If there is no orthomosaic or the match fails, `map_*` stays empty and `quality.map_registered = false`. Anything that answers on the map then says its positions are approximate rather than guessing.
- Metres need the drone's altitude, or the ground sample distance of a GPS-placed orthomosaic (#45). Until one is available, the `_m` fields stay empty.

### 2.5 Scene filters (essay §2)

A new module, `core/objects/scene.py`, evaluates shapely predicates over each track's `TrackPoint` positions: map positions when the track is registered, otherwise `ref` positions, and the response says which.

**`Zone`** model: `account_id` (or `upload`), optional `video`, `name`, `kind` (`polygon` or `line`), `coords` (JSON list of points), `space` (`map` or `ref`). CRUD at `/api/v1/videos/zones/`. A query can name a saved zone or pass coordinates inline.

New `/objects/` parameters (each takes a zone id or inline coordinates):

| Parameter | Meaning | Queries |
|---|---|---|
| `enters` | Has a point inside the polygon (`bbox` remains as a cheap prefilter) | 10, 34 |
| `avoids` | Has no point inside the polygon | 35 |
| `in_area` + `t_from`/`t_to` | Inside the polygon during the interval | 40 |
| `crosses` + `direction` (`left_to_right`, `right_to_left`, `any`) | The path segment crosses the line, with the side change giving direction | 36, 94 |
| `dwell_in` + `min_dwell`/`max_dwell` | Seconds spent inside the polygon | 37, 62, 64 |
| `sequence` | Comma-separated zones entered in this order | 39 |
| `turn` (`left`, `right`, `left_then_right`, …) | Signed heading changes over 45° along the smoothed path | 30 |
| `similar_path_to` + `max_frechet` | Discrete Fréchet distance to another track's path | 38 |

`/objects/stats/` takes the same parameters, so "count over time inside an area" is `?in_area=Z&group_by=minute` (Q62, Q67, Q68, Q70, Q71).

Filters that need points run in Python after the database prefilters (class, colour, time, `bbox`); results are capped per request and the response says when the cap was hit.

### 2.6 Heatmaps (essay §3)

`GET /api/v1/videos/objects/heatmap/?kind=activity|dwell|paths` with the same filters as `/objects/`:

- **activity**: count of sightings per grid cell;
- **dwell**: stationary seconds per cell;
- **paths**: tracks drawn as polylines and accumulated, so common paths stand out.

The grid matches the orthomosaic (or the first frame for unregistered tracks), at `cell` pixels (default 16). The response holds the grid as a small JSON array and a colour PNG uploaded to `{acct}/images/{vid}/objects/heatmap_{kind}.png` with a read-SAS URL, ready to lay over the orthomosaic. Across all of an account's flights it is only produced when they share a registered orthomosaic (otherwise that's PR 6, sites). The heatmap of change between revisits is also PR 6.

### 2.7 Endpoints

All endpoints use `IsAuthenticated` and `IsAccountOwner`; for `upload_id`, the upload's owner must be the requesting user.

**`GET /api/v1/videos/objects/`**: filters tracks.

| Parameter | Meaning |
|---|---|
| `account_id` or `upload_id` (one required) | |
| `video_id` | One flight, or omit it to search all of the account's flights (the drone equivalent of "across cameras") |
| `class`, `color` | Comma-separated |
| `state` | Dominant state |
| `min_speed`, `max_speed` | Body lengths per second, or m/s when known |
| `min_duration` | Seconds |
| `min_stop`, `max_stop` | Longest stop, seconds |
| `heading`, `heading_tol` | Degrees on the map |
| `min_size`, `max_size` | |
| `t_from`, `t_to` | Seconds into the video |
| `recorded_from`, `recorded_to` | Dates |
| `bbox` | Rectangle on the map (`ref` when unregistered) |
| `ordering` | `speed`, `-speed`, `duration`, `first_t`, `recorded_at`... |
| `include=points` | Adds the sightings |

The response is paginated tracks with a read-SAS thumbnail URL.

**`GET /api/v1/videos/objects/stats/`**: the same filters plus `group_by=class|color|state|video|minute`. It returns counts, totals and peak simultaneous, for "which categories appear most often" (Q72) and "how does activity change over time" (Q73).

### 2.8 Chat

`chat_tracking.tracking_context()` reads the store when it has rows, and falls back to the JSON otherwise.

- A vehicle question is first turned into filters by keyword rules (an instruct-model fallback is left for later). For example, "how many red trucks were stationary?" becomes `class=truck&color=red&state=stationary`.
- The exact count from the database is passed to Qwen as a fact, with the "model estimates" caveat.

### 2.9 Tests

All tests run offline, with the detector, blob storage and orthomosaic mocked:

- the models and the migration;
- writing the store from a synthetic pipeline run (stops, heading, size, colours);
- placing points on the map with a known transform, and the fallback when the match fails;
- the SORT tracker's results written for an upload, and its `ground_compensated = false` flag;
- every filter and ordering on `/objects/`, and the `/objects/stats/` grouping;
- each scene predicate on synthetic paths (enters, avoids, crosses in both directions, dwell, sequence, turn, Fréchet), with map and `ref` spaces;
- zone CRUD;
- heatmap grids for each kind;
- owner isolation (accounts and uploads);
- the chat context reading from the store.

Then the full suite, and a live check:

- re-run `/vehicles` on account 5 / video 2 so the store fills (there is no backfill);
- query `/objects/?class=truck&state=stationary&ordering=-duration`;
- draw a zone on its orthomosaic and query `enters`, `crosses` and `dwell_in`; fetch each heatmap kind;
- ask the chat a filtered question.

### 2.10 Not in this PR

- A console panel (zone drawing and heatmap overlay come in a dvsa-platform PR).
- Backfill of videos tracked before this PR: they fill the store when `/vehicles` runs again.
- People and other classes.
- Live alerts on zones (PR 5).
- Colour accuracy: colours come from a small nadir crop and will be rough, and the PR description will say so.

---

## 3. Later PRs

The numbering follows the essay's order. The essay's PR 2 is now part of PR 1, and the artifact ledger (§3.1) takes its slot. PRs 7, 9 and 11 are additions that came out of the query check in §4. PR 8 is the essay's "Cases and evidence" (§8), which its "Where to start" list leaves out.

| PR | Scope | Main queries it adds |
|---|---|---|
| **2. Artifact ledger** (new; scene filters and heatmaps were folded into PR 1) | One catalog of every artifact a video has, blob as the source of truth, staleness marks, one read path for chat. See §3.1 | (all: faster, cheaper, consistent answers) |
| **3. Synopsis on the orthomosaic** | `PUT /videos/synopsis/`, a background job: object tubes warped onto the orthomosaic, greedy packing in time, rendered to MP4 with each object's original time printed. Takes the `/objects/` filters. Every tube keeps a link back to its source time range | 18, 82 |
| **4. Appearance** | DINOv2 embeddings of the clearest crops, stored in pgvector. Rejoin broken tracks within a video. `POST /videos/objects/similar/` takes a track or an uploaded crop and searches all of the account's flights. **Attributes from Qwen2.5-VL on the thumbnails**: body type (van, pickup, SUV, box truck), what it carries or tows (boat, trailer, tyres, furniture) | 1, 3, 5, 6, 25, 27, 42, 44, 48, 49, 76–80, 84, 86 |
| **5. Rules and alerts** | A saved `/objects/` query plus a condition (count, dwell, crossing). Evaluated when a job finishes writing tracks; fires `alert.detection_triggered` through the existing webhooks. Live RTMP/SRT windows come afterwards | 88, 91, 93–97 |
| **6. Sites and revisits** | A `Site` groups flights over the same ground, and each flight's orthomosaic is registered to the site's first. Aggregates per site over time, a change layer (difference of two registered orthomosaics), and unusual-increase detection against the site's history | 9, 13 (partly), 17, 69, 73–75 |
| **7. Interactions** (new) | Pairwise trajectory analysis on the map: closest approach, separation decreasing over time, crossing paths, following, converging, opposite directions, stopping abruptly near another object. Measures in metres only when scale is known; otherwise relative, with that stated. No collision-risk claims (the queries document notes BriefCam doesn't make them either) | 51–60 |
| **8. Cases and evidence** (essay §8) | A `Case` holding video IDs, track IDs and notes; clip export before and after an event; a PDF of thumbnails, times, positions and map crops. Chat can add to the open case | 14, 81, 85, 87 |
| **9. People and other classes** (new) | Optional detector classes `person` and `boat`, with the same store and filters. Class, position, dwell and counts only: at survey height a person is a few pixels wide, so no clothing or carried-object attributes | 8, 11, 15, 37, 53, 61, 65, 66, 89, 92 |
| **10. Queues and GPU workers** | Separate Celery queues (CPU, GPU, render, light) and splitting long videos into chunks | (scale, not queries) |
| **11. Query benchmark** (new) | The 97 queries as an evaluation set (`tests/benchmarks/briefcam_queries.yaml`): each one with the endpoint or chat call that answers it, the evidence required and pass criteria, run against sample flights. This is the document's closing recommendation | all supported |

### 3.1 PR 2: the artifact ledger (owner, 31 Dec 2026)

PR 2's slot is free, because scene filters and heatmaps were folded into PR 1. The ledger takes the slot. It comes before the synopsis because every later PR adds another kind of artifact, and each one added without a ledger makes the problem below worse. Source: `Vaidio-Irisity.pdf`, §1 "Memory Without a Ledger".

**The problem.** A video's artifacts live in five places, each chosen by the feature that made it:

| Artifact | Where it lives | In `{account_id}/images/{video_id}/`? | Removed with the video? |
|---|---|---|---|
| Keyframes, corners, orthomosaic, reconstruction, tracked video | Blob: `frame…`, `corners/`, `orthomosaic…`, `vggt/`, `vehicles/` | Yes | No |
| Track thumbnails, heatmaps | Blob: `vehicles/thumbs/`, `objects/` | Yes | No |
| Tracks, points, zones | Database: `ObjectTrack`, `TrackPoint`, `Zone` | No | Yes (cascade) |
| Frame captions and embeddings, local | pgvector table `dvsa_frame_docs` | No | No |
| Frame captions, tags and embeddings, Azure | The account's search index | No | No |

`VideoEntity.delete_video()` deletes only the row. The costs:

- **Different lifetimes.** Blobs, pgvector rows and index documents outlive their video.
- **Silent staleness.** Video 9/6 tracked its vehicles before its reconstruction existed, so no track has a map position, and nothing records that.
- **Repeated access checks.** Endpoints, SAS links and the index each check the account their own way.
- **Chat stitches the answer.** One agent per store, tokens for each, and a fallback when one is slow. The repeated-orthomosaic regression (`db14596`) came from such a fallback.
- **Blob is not the full record.** Database-only artifacts can't be restored from the account's storage.

**The PR.** One PR, `feat/artifact-ledger`, built in four separate steps, each with its own commit and tests:

1. **Catalog.** A model `VideoArtifact`: account, video, `kind` (keyframes, corners, orthomosaic, reconstruction, tracked_video, tracks, thumbnails, heatmap, frame_docs), `blob_path`, producing job and its settings, the inputs it was built from (`depends_on`, a list of other artifact ids), `created_at`, `state` (ready, stale, failed). Every producer registers what it writes through one helper, `ledger.record(...)`. A management command, `ledger_backfill`, fills the catalog for existing videos by listing their blob folders and counting their rows. Deleting a video goes through `ledger.purge(video)`, which deletes the listed blobs, the pgvector rows and the index documents, then the row.
2. **Blob as the source of truth.** Each database-only artifact also gets a JSON Lines snapshot under the video's folder, rewritten whenever its producer writes. Tables and indexes become caches. Query work stays in the database. Built (31 Dec 2026), with the owner's defaults: restore only by command, zones included, plain `.jsonl`.

   | Snapshot | Written by | Holds |
   |---|---|---|
   | `objects/tracks.jsonl` | a vehicle run saving its tracks | every track, its points nested |
   | `objects/zones.jsonl` | creating, editing or deleting a zone | name, kind, space, coordinates, owner |
   | `search/frame_docs_local.jsonl` | local RAG indexing | keyframe documents with embeddings; the model id in the header |
   | `search/frame_docs_azure.jsonl` | ingest | the documents sent to the account's index, vectors included |

   Each file starts with a header line (kind, format version, count, time written). The catalog row keeps the snapshot's path, and is marked `failed` when the write fails; the producer never fails over it. `manage.py ledger_restore --account N --video N [--only tracks|zones|frame_docs]` replaces the database copies from the snapshots, skipping pgvector documents built with a different model. `ledger_backfill` writes missing snapshots from the databases; the Azure snapshot can come only from the next ingest, because the index's vectors can't be read back reliably.
3. **Staleness.** When an artifact is rebuilt, everything whose `depends_on` names it is marked stale. Endpoints return `"stale": true` with the artifact. Chat says a result is out of date instead of using it silently. Nothing re-runs on its own. Built (1 Jan 2027), in its own PR now that PR #49 is merged:

   - **One table of inputs.** `ledger.INPUTS` names what each kind is built from: orthomosaic ← flight record, tracks ← orthomosaic and reconstruction, heatmap ← tracks, local frame documents ← reconstruction, Azure frame documents ← keyframes. Links between rows only cover inputs that already existed, so the table is what catches video 9/6: tracked before its reconstruction existed. The reconstruction has no input in the table: it's built from its own keyframes under `vggt/`, and the corner frames are a side stage nothing reads. A map search reruns the job's query stage only, so it isn't a rebuild, and the backfill ignores what searches write (`vggt/output/<query>/`, the manifest, the orthomosaic choice cache).
   - **Build time.** `built_at` is when the artifact was made. A producer sets it to now. The backfill takes it from the newest blob of the artifact, and the vehicle run's thumbnails and report stand in for tracks, which carry no time of their own.
   - **Marking.** Recording an artifact marks stale every row that is built from it and was made earlier, then everything built from those. The rebuilt artifact itself is ready again. `stale_because` says which input and when. Re-running the stale producer clears the mark. The backfill never clears a mark and never marks by recording; it compares build times once (`ledger.reconcile`).
   - **Where it shows.** The object list, stats and heatmap responses, the orthomosaic status and the reconstruction status carry `"stale": true` and `"staleBecause"`. A chat answer that rests on stale tracks, frame documents or a stale reconstruction ends with one sentence saying so and what to re-run.

   **Fixes from the live test of PR #49 (video 5/7, LastRun22), in the same PR:**

   - The orthomosaic of a 5.5 s night video failed: OpenSfM found 6 usable frames without enough overlap. That's the data, not a regression, but the user saw `Process exited with 1. See /odm-work/...`. Failures now carry a plain reason (`reasonCode`: features, memory, unavailable, no_source, failed) and the raw error stays in the server log. A reason stored before the change is reworded when read.
   - Chat's second pass looked only for the stitched orthomosaic, so a video whose stitch failed got no map at all. It now falls back to the 3D reconstruction's top-down view, labelled as such, the same order the object store uses. The map isn't copied into the keyframe folder: keyframes are moments of the flight with a time, and a map among them would be captioned, indexed and cited as one.
   - "Use the orthomosaic" was not honoured (LastRun23, video 5/2): chat answered from keyframe captions and guessed "160 pixels" and "120 feet". A question that names the orthomosaic or the top-down map is now answered from the map itself (`core/local_rag/map_answer.py`), ahead of search. For a distance, the vision model boxes the two places on the map, the distance between the box centres is measured in map pixels, and the vehicle detector finds the cars between them, tile by tile, to set the scale: car lengths always, feet or metres when the question gives a car's size. The map with both boxes, the measured line and the cars is shown under the answer so the user can check it, and the second pass doesn't rewrite a measured answer. Other map questions are answered by the vision model looking at the map. Live on video 5/2: 18.6 s, 43 cars between the two buildings at 43 px each, about 1073 ft.
4. **One read path.** `GET /api/v1/videos/{id}/catalog/` lists a video's artifacts, their state and their links, behind one access check. Chat gets one planner in place of the per-store calls. It runs the track filters first (cheap and exact), then pgvector, then the 3D scene, and calls Qwen only to check evidence or settle ambiguity. The Azure path stays and takes the place of pgvector when it's on. Built (1 Jan 2027), in its own PR now that PR #50 is merged:

   - **Catalog endpoint.** `GET /api/v1/videos/{id}/catalog/` (`{id}` is the account video's id, the `video_id` of the other endpoints). One entry per artifact: kind, variant, state, `builtAt`, `dependsOn` (the inputs table plus any links), `stale` and `staleBecause`, where it is stored, and a 24-hour read link for a single stored file (folders such as `vggt/` get none). Another account's video is not found; `account_id` naming another account is refused. With `DVSA_OBJECTS_STORE` off, tracks and zones are left out.
   - **Planner** (`core/local_rag/planner.py`). Reads the catalog once per chat turn. In order: the map answer, only when the video has a map; an exact answer from the track filters for a plain count ("how many red trucks were parked?"), with no language model and no second pass (any other word, such as a place or a time, sends the question on); frame search, Azure when it is up, else the local index; the 3D scene, only when the video has a reconstruction and 3D is on; then the local model writes the answer. A video the catalog knows nothing about is probed as before.
   - **Search without 3D.** The local index is now built from the best frames a video has: the 3D keyframes when there is a reconstruction, else the frames from `/extract-frames/` (`frame12.jpg`, captioned into `captions/frame_captions.json`, with times from their rows). It is the ledger's `frame_docs:frames`, built from the key frames, so re-extracting marks it stale. Chat no longer requires 3D to search: with Azure down and no reconstruction it answers from the extracted frames, or says why it can't yet (being prepared, no frames, nothing matches).
   - **A stale index rebuilds itself.** When the local index is stale, or a reconstruction has appeared since it was built from the extracted frames, chat starts a rebuild in the background and answers from the current rows meanwhile, with the stale note ("ask again in a few minutes").
   - **Fix from the live test of PR #50 (video 8, LastRun24).** The tracked video ended on "vehicles tracked in view: 0" although 101 vehicles were tracked. That line was the count for the frame on screen, and the flight ended on a dark view (7 faint detections, none confirmed). The panel now says "in this frame", and the video ends with a 2-second card of the whole run's totals (IDs, those lasting 1 s, most at once, by type, by main state).

**Not in this PR.** The observation ID that ties each detection's crop, embedding, track and map position together is part of PR 4 (appearance), and builds on the catalog. Console changes (a catalog panel and "refresh" on stale items) come in a dvsa-platform PR.

**Tests.**

- `record` and `purge` round trip: blob, pgvector, index and rows are all removed.
- Backfill finds every kind from a fake blob listing.
- Snapshot then restore reproduces the tracks and frame documents exactly.
- Rebuilding a reconstruction marks the tracks that depend on it stale.
- The catalog endpoint refuses another account's video.
- The planner skips Qwen when the filters answer the question.
- With `DVSA_OBJECTS_STORE` off, the catalog still lists blob artifacts and leaves out tracks.



#### 3.1.1 Step 1 in detail: the catalog

**Model.** `VideoArtifact` in `apps/videos/models.py`, with a new migration in `apps/videos/migrations/`. It has no foreign key to the video, only `account_id` and `video_pk` as plain values, the same pair the blob paths use. That way the catalog outlives a deleted row and can still drive cleanup of what the row left behind.

| Field | Meaning |
|---|---|
| `account_id`, `video_pk` | Owner and video, both indexed |
| `kind` | `keyframes`, `corners`, `orthomosaic`, `flight_log`, `reconstruction`, `tracked_video`, `tracking_report`, `tracks`, `thumbnails`, `heatmap`, `frame_docs` |
| `variant` | Tells apart several artifacts of one kind: the heatmap kind, the vehicles time window. Empty otherwise |
| `store` | `blob`, `db`, `pgvector` or `index` |
| `location` | A blob path or prefix, or the table or index name |
| `producer`, `params` | The endpoint or job that wrote it and the settings it used |
| `items`, `size_bytes` | Count of files or rows, and total size, where cheap to know |
| `depends_on` | Other artifacts it was built from. Filled now, used in step 3 |
| `state` | `ready`, `stale` or `failed` |
| `created_at`, `updated_at` | |

`(account_id, video_pk, kind, variant)` is unique, so a re-run updates its row rather than adding one.

**Helper.** `apps/videos/ledger.py`:

- `record(...)`: update or create one row. Best effort: a failure is logged and never fails the producer.
- `artifacts(account_id, video_pk)`: the rows, newest first.
- `purge(account_id, video_pk)`: one pass of the delete described below. Safe to run again at any point.

**Delete (owner, 31 Dec 2026).** A video and its source MP4 must never outlive each other. Deleting either one makes the video inactive at once; the rest follows, with retries until nothing is left.

1. **Mark.** `VideoEntity.status` becomes a new value, `Deleting`. The default manager hides such videos, so no endpoint, chat turn or job can start on them. Purge uses a second manager, `all_objects`.
2. **Derived artifacts.** Delete the blobs under `{account_id}/images/{video_pk}/`; the documents the chat's own scope selects in the account's index (`account_id eq '<acct>' and (startswith(path, '<acct>/images/<video>/') or video_id eq '<video>')`); the pgvector rows (`store.delete_video`); and the track, point and zone rows.
3. **Source.** Delete the MP4 named by `video_url` / `sas_url`. It may live outside `images/{video_pk}/`, because it maps one-to-one to the video.
4. **Row.** Delete the `VideoEntity` (its `ImageEntity` rows cascade), then its catalog rows.

Every step treats "already gone" as done, so a pass can be repeated, or restarted after a crash, without harm. Steps 1–3 may fail and be retried. Step 4 runs only when steps 2 and 3 have succeeded and no job for the video is still running; a job that finishes after step 2 leaves output that the next pass removes. Progress is kept on a `VideoPurge` row: state, attempts, last error and steps done.

A missing source MP4 found any other way, for example during backfill, also starts a delete. This happens only on a definite "blob not found". An authorization or network error never counts as missing, because the storage credentials have failed before ("Signature did not match").

**Producers that call `record`.**

| Producer | Kind | Location |
|---|---|---|
| `frame_extract.py` | `keyframes` | `…/frame…` blobs |
| `views.py` corners, `vggt_slam.py` corners stage | `corners` | `…/corners/` |
| `orthomosaic_jobs.py` | `orthomosaic` | `orthomosaic_blob_name` |
| `views.py` flight-log upload | `flight_log` | `flight_log_blob_name` |
| `vggt_slam.py` `_upload_paths` | `reconstruction` | `…/vggt/` |
| `vehicles.py` | `tracked_video`, `tracking_report` | `…/vehicles/…` (variant = window) |
| `object_store.py` | `tracks` (db), `thumbnails` | `videos_objecttrack`, `…/vehicles/thumbs/` |
| `object_views.py` heatmap | `heatmap` (variant = kind) | `…/objects/heatmap_{kind}.png` |
| `local_rag/indexer.py` | `frame_docs` (pgvector) | `dvsa_frame_docs` |
| `session.py` / `document.py` | `frame_docs` (index) | the account's index name |

**Commands.**

- `manage.py ledger_backfill [--account N] [--video N]`: lists each video's blob folder and maps its subfolders to kinds. It counts track rows, pgvector rows and the video's frame documents in the account's index (the chat's own filter). A video whose source file is definitely gone is deleted.
- `manage.py ledger_purge [--account N --video N | --pending]`: for operators. Marks and purges one video, or retries every unfinished delete. There is no dry run.

**Endpoint.** Users delete a video id, never a file: there is no endpoint that deletes the source MP4 or any artifact on its own, and the MP4 goes only as part of its video's delete. `DELETE /api/v1/videos/video-entities/<pk>/` (the console's existing resource, which until now deleted only the row) checks the account, marks the video, starts a purge in the background and answers `202` with the `VideoPurge` state. Calling it again retries and shows progress; after the video is gone it answers `404`. A `Deleting` video is `404` to `GET`, like any hidden video. `account_id`, `sas_url`, `video_url`, `index_name` and `status` become read-only in the video serializer: a user who could repoint `sas_url` could make a delete remove another video's file. The existing `DELETE /videos/<pk>/` is for the older upload record (`Video`, a local file with no blob artifacts) and stays as it is.

**Switch.** None. Recording adds one row per artifact and can't break a producer. `DVSA_OBJECTS_STORE` still decides whether tracks exist at all.

**Findings from mapping the code.**

1. Frame documents are already scoped. Each account has its own index (`dvsa-index-s-<account>`) and every document carries a filterable `video_id`. The local pgvector table is keyed by `(account_id, video_id, frame)`, the same convention, so no re-indexing is needed. If a difference turns up during the build, the local table is brought in line with Azure and re-indexed (owner's decision).
2. The source MP4 is stored at `{account_id}/{uuid}.ext`. That's fine: it maps one-to-one to the video, and the delete above keeps their lifetimes together.
3. Nothing deleted a `VideoEntity` or cleaned up after one: `delete_video()` is never called. The delete above closes that gap.

**Tests** (`tests/test_ledger.py`):

- A re-run updates its row and doesn't duplicate it.
- A failing `record` doesn't fail the producer.
- Each producer in the table records its kind, with blob and Azure faked.
- Backfill maps a fake blob listing to kinds and counts.
- Purge removes blobs, index documents, pgvector rows, track rows, the source MP4, the video row and catalog rows for that video only, leaving the account's other videos.
- A `Deleting` video is invisible to the list, detail, chat and job endpoints.
- A failure in any step leaves the video `Deleting`; a second pass finishes it. Running a pass twice, or after the video is gone, changes nothing.
- The row isn't deleted while a job for the video is running.
- An authorization error on the source blob doesn't start a delete; a definite not-found does.
- The endpoint answers `202`, then `404` once the video is gone, and refuses another account's video.
- Another account's video is untouched by backfill and purge.

**Not in step 1.** The snapshots (step 2), stale marking (step 3), the catalog endpoint and planner (step 4), and console changes (a delete button and progress, in a dvsa-platform PR).

---

### 3.2 What each kind of artifact is for (1 Jan 2027)

A reference for step 4, whose planner has to pick among these. "Flag" is what turns the producer on; defaults are in brackets.

| Artifact | What it is | Where it lives | Made by (flag) | Used for |
|---|---|---|---|---|
| **Frame embeddings, Azure** | One 1536-number vector per extracted frame, from Azure AI Vision's image embedding (padded to 1536) | The account's search index `dvsa-index-s-<account>`, field `vector`; copy in `search/frame_docs_azure.jsonl` | Ingest on upload, when Azure is configured | Chat's search agent: vector search fused with keyword search over captions and tags |
| **Frame embeddings, local** | One 384-number vector per 3D keyframe (`BAAI/bge-small-en-v1.5` over its caption and tags), or, without a reconstruction, per extracted frame (over its caption) | pgvector table `dvsa_frame_docs`; copy in `search/frame_docs_local.jsonl` | Local indexer, started by chat (`DVSA_LOCAL_RAG` [on] + `DVSA_PGVECTOR_URL`); 3D keyframes need `VGGT_ALLOWED` [off] for the reconstruction, extracted frames need nothing more | Chat's local path: the stand-in for the Azure index |
| **Frame embeddings, CLIP** | One CLIP ViT-L/14 image vector per 3D keyframe | `vggt/data/frame_features/frame_embeddings.npz` | 3D reconstruction, frame features stage (`VGGT_ALLOWED`) | Map search ranks whole keyframes for a phrase (the keyframe and similarity panels under a 3D answer) |
| **Object detections** | Boxes with a class and a score | Azure AI Vision's `objects` in each index document; the vehicle detector's boxes are kept only as tracks (below); cars found on the orthomosaic for a map answer are not stored | Ingest (Azure); vehicle tracking; a map answer | Keyword search over objects (Azure); tracking; the scale of a measured map answer |
| **Captions** | A sentence describing a frame | Azure: `caption` and `description` in each index document. Local: the Qwen2.5-VL caption of each 3D keyframe, in `dvsa_frame_docs` | Ingest (Azure); local indexer (Ollama on the host) | Keyword and vector search; the text chat cites |
| **Tags** | Short labels for a frame | Azure: `tags` and `labels` from Azure AI Vision. Local: aerial tags scored by CLIP against a fixed vocabulary, `vggt/data/frame_features/frame_tags.json`, folded into the local documents | Ingest (Azure); 3D reconstruction (`VGGT_ALLOWED`) | Keyword search; the local documents' text |
| **Annotations** | A searchable index field, boosted 1.5x in ranking | `annotations` in the index schema | Nothing writes it today; it is empty | Reserved for analyst notes. Nothing reads it but the ranking boost |
| **Graph** | A spatio-temporal knowledge graph: accounts, videos, frames, objects, concepts, places, grid cells and their relations | Files written by the sample: `dvsa_kg.graphml`, `.json`, `.cypher` | `examples/knowledge_graph/index_to_graph.py`, run by hand over an Azure index | An offline sample (PR #35). Not stored by the API and not used by chat |
| **Object store** | Tracks (class, times, speeds, stops, colour, boxes in video and map space), their points, and zones | Tables `videos_objecttrack`, `videos_trackpoint`, `videos_zone`; copies in `objects/tracks.jsonl`, `objects/zones.jsonl`; thumbnails in `vehicles/thumbs/` | Vehicle tracking and the generic tracker (`DVSA_OBJECTS_STORE` [on]; map positions need `DVSA_OBJECTS_GEOREF` [on] and a map) | `/objects/` filters, stats, heatmaps and zones; tracking facts in chat |
| **pgvector** | The Postgres database with the `vector` extension (container `dvsa_pgvector`) | Table `dvsa_frame_docs`, keyed by account, video and keyframe | Started by the compose stack; used only when `DVSA_PGVECTOR_URL` is set | Holds the local frame embeddings above |
| **3D reconstruction artifacts** | Keyframes, point clouds, the fused semantic point cloud, CLIP features, frame features and tags, navigation maps, `output/scene_aligned.ply`, `output/occupancy_grid.png`, one folder per map search (`output/<query>/`: result, highlight, heatmap), and the manifest `vggt_slam.json` | `{account}/images/{video}/vggt/` | `/vggt-slam/` on a GPU (`VGGT_ALLOWED`) | "Where is X" answers from the 3D map, the heatmap under them, the keyframes the local index captions, the fallback map |
| **`orthomosaic.jpg`** | The stitched map: the video's frames stitched by OpenDroneMap, with the flight record's positions when there is one. The sharpest map | `{account}/images/{video}/orthomosaic.jpg` | On upload (`DVSA_ORTHOMOSAIC_AUTO` [on]) or "Rebuild orthomosaic" | First choice for track map positions, chat's second pass and map answers; shown when it matches the 3D map |
| **`orthomosaic_approx.png`** (+ `_trajectory`) | A top-down render of the 3D point cloud; the `_trajectory` version has the flight path drawn on it | `vggt/output/` | 3D reconstruction, occupancy stage | The map when there is no stitched one; the flight path view |
| **`orthomosaic_2d.png`** (+ `orthomosaic_occupancy_overlay.png`) | A top-down image painted from the fused voxels at the navigation grid's resolution, aligned pixel for pixel with `occupancy_map.pgm`; the overlay lays one on the other | `vggt/data/navigation/exports/` | 3D reconstruction, navigation stage | Navigation and occupancy views; offered as downloads. Not used by chat |
| **`orthomosaic_choice.json`** | A cached comparison (matching features) of the stitched map and the 3D render | `vggt/` | Written the first time the reconstruction status is read | Decides which map the console shows |
| **Drawn over a map** | `objects/heatmap_{activity,dwell,paths}.png`, `objects/map_answer.jpg` | `{account}/images/{video}/objects/` | `/objects/heatmap/`; a measured map answer | Shown under an answer; rebuilt on request |

The 3D renders are PNG files, not JPEG. Only the stitched map is a JPEG.

**What chat can still answer when features are off.** Updated for step 4, which added the extracted-frame index and the exact counts.

| Setup | What answers |
|---|---|
| Azure search up | The Azure team over the Azure frame embeddings, captions, tags and objects |
| Azure down; 3D reconstruction on and done; local index on | Local frame embeddings plus the 3D map, with keyframe looks and the tracking report |
| Azure down; 3D reconstruction done; local index off or empty | The 3D map alone |
| Any of the above, and the question names the orthomosaic | A map answer, when the video has a stitched map or a 3D render and Ollama is up |
| Azure down; no 3D reconstruction (3D off, the default, or not run); local index on | The local frame embeddings of the extracted frames (step 4), with looks at those frames. Until the index is built, chat says the frames are being prepared; a video with no extracted frames is asked to extract them |
| A plain vehicle count, tracks stored | An exact answer from the object store, whatever else is on (step 4) |
| Azure down; local index off or pgvector unreachable; no 3D | A fixed "Frame search is unavailable right now" message |

## 4. Coverage check against the 97 BriefCam queries

Key:

- **PR1** means this PR (object store, scene filters and heatmaps) answers the query.
- **PR n** means a later PR from §3 answers it.
- **Partial** means a coarse answer only, with the limit stated after it.
- **No** means not planned, with the reason.

"Camera" in the queries maps to "flight" in dvsa-api, since each flight is one recording of an account.

### 4.1 Documented customer investigations (1–18)

| # | Query (short) | Plan | Notes |
|---|---|---|---|
| 1 | Van matching a description near a bus stop | PR4 + PR1 area | "Van" needs body-type attributes; "near" needs an area on the map |
| 2 | Licence plate of the vehicle | **No** | The essay says not to copy plate reading: plates are a few pixels wide from a nadir drone |
| 3 | Similar vehicles in the days before | PR4 (+ PR1 `recorded_from/to`) | Search across the account's earlier flights |
| 4 | Driver of a vehicle in earlier recordings | **No** | Identifies a person; not feasible or appropriate from the air |
| 5 | Vehicles carrying discarded furniture to a dumping site | PR4 + PR1 area | Cargo attribute from Qwen-VL; Partial (cargo is often hidden) |
| 6 | Trucks towing boats or carrying tyres | PR1 (truck) + PR4 | Towing and carrying are VLM attributes |
| 7 | Traveller in a blue jacket | **No** | Clothing isn't visible at survey height |
| 8 | Person entering a restricted area | PR9 + PR1 area / PR5 | Whether it was authorized can't be seen |
| 9 | Rental cars returned per vendor | **PR1** (+ PR6) | One labelled area per vendor; entries counted |
| 10 | Vehicles that entered a parking lot | **PR1** | `enters` a drawn polygon |
| 11 | Passenger-flow bottlenecks | PR9 + PR1 heatmap | Dwell heatmap of people |
| 12 | Find a visitor separated from a companion | **No** | Identifies a person |
| 13 | Evidence for a lost-property report | Partial (PR6) | Change layer between revisits; objects left during one flight aren't tracked |
| 14 | Footage of a construction mishap | Partial today + PR8 | Chat, captions and the 3D map find the place; cases collect the evidence |
| 15 | Which ferry landing is congested | PR9 (boat) + PR1 area | Counts and dwell per area |
| 16 | People or vehicles across many cameras | PR1 (vehicles, all flights) + PR4; people PR9 | |
| 17 | Locations with repeated activity | PR1 (Partial) + PR6 | Heatmaps within a flight now; across revisits in PR6 |
| 18 | Objects matching criteria across a camera network | **PR1** (+ PR3 synopsis) | Class, colour, state, speed and time across all flights |

### 4.2 Licence plates and vehicle history (19–28)

| # | Plan | Notes |
|---|---|---|
| 19–24 | **No** | Plate reading (exact, wildcard, fuzzy, which camera, when, watchlist). Out of scope per the essay |
| 25 | PR4 | Same vehicle in other flights by appearance |
| 26 | **PR1** | `t_from/t_to` + `include=points` |
| 27 | PR4 + PR1 | Earlier sightings, ordered by `recorded_at` |
| 28 | PR1 colour + coarse type; PR4 body type | Make and model: **No** (not resolvable from above) |

### 4.3 Movement, paths and dwell (29–40)

BriefCam's area and line filters work on image-space boxes. On a moving drone those are not the same place from one frame to the next, so dvsa-api uses ground and map coordinates for all of these.

| # | Query (short) | Plan |
|---|---|---|
| 29 | Stopped for 5–10 s | **PR1** (`min_stop`/`max_stop`) |
| 30 | Moved left, then turned right | **PR1** (`turn`) |
| 31 | Travelling in a given direction | **PR1** (`heading`) |
| 32 | Faster than others | **PR1** (`ordering=-speed`) |
| 33 | Slowest vehicles | **PR1** (`ordering=speed`) |
| 34 | Entered a region | **PR1** (`enters`) |
| 35 | Avoided a region | **PR1** (`avoids`) |
| 36 | Crossed a line in a direction | **PR1** (`crosses` + `direction`) |
| 37 | People inside an area for a duration | PR1 `dwell_in` + PR9 (people) |
| 38 | Followed about the same path | **PR1** (`similar_path_to`) |
| 39 | Passed through a sequence of regions | **PR1** (`sequence`) |
| 40 | In a region during an interval | **PR1** (`in_area` + time) |

### 4.4 Appearance and similarity (41–50)

| # | Plan | Notes |
|---|---|---|
| 41, 43, 45 | **No** | Clothing and carried items on people: too small from the air |
| 42, 44, 48, 49 | PR4 | Similar vehicle, from another flight, or from an uploaded reference image |
| 46 | **PR1** | Type + colour (colour is coarse) |
| 47 | **PR1** | `min_size`/`max_size` (body-length pixels; metres when scale is known) |
| 50 | **PR1** (+ PR4) | Filters combine |

### 4.5 Interactions and hazards (51–60)

| # | Plan | Notes |
|---|---|---|
| 51, 52, 54–57, 59, 60 | PR7 | Pairwise trajectories on the map |
| 53 | PR7 + PR9 | Needs people |
| 58 | PR7, Partial | Near-misses only, as closest approach; no collision-risk estimate, and metres only with known scale |

### 4.6 Operational analytics (61–75)

| # | Plan |
|---|---|
| 61, 65, 66 | PR9 + PR1 areas (66 also PR6) |
| 62, 64, 67, 68, 70, 71 | **PR1** (`dwell_in`, `in_area` + `group_by=minute`) |
| 63 | **PR1** (activity heatmap) |
| 69, 74, 75 | PR6 |
| 72 | **PR1** (`/objects/stats/?group_by=class`) |
| 73 | **PR1** within a flight (`group_by=minute`); PR6 across flights |

### 4.7 Multi-camera and historical investigation (76–87)

| # | Plan |
|---|---|
| 76, 79, 80, 84, 86 | PR4 (+ PR1 points and `recorded_at`) |
| 77, 78 | PR4 + PR1 (`ordering=recorded_at`) |
| 81, 85, 87 | PR8 |
| 82 | PR3 (each synopsis tube links to its source clip) |
| 83 | **PR1** |

### 4.8 Monitoring and events (88–97)

All of these are evaluated after the flight first (PR5); live windows come later.

| # | Plan | Notes |
|---|---|---|
| 88, 95 | PR1 areas + PR5 | |
| 89, 92 | PR9 + PR5 | |
| 90 | **No** (plates); Partial via PR4 + PR5 | An appearance watchlist, not a plate watchlist |
| 91, 96 | PR1 areas + PR5 | |
| 93, 97 | PR1 filters + PR5 | |
| 94 | PR1 `heading`/`crosses` + PR5 | |

### 4.9 Summary

| | Queries | Count |
|---|---|---|
| Answered by **PR1** (fully, or as the main piece) | 9, 10, 18, 26, 29–36, 38–40, 46, 47, 50, 62–64, 67, 68, 70–73, 83 | 28 |
| Partly by PR1 (coarse type, one flight only) | 16, 17, 28 | 3 |
| By later PRs (3–9), some only partly (5, 13, 14, 58, 90) | the remaining queries | 53 |
| **Not planned** (plates, identifying people, clothing; confirmed by the owner) | 2, 4, 7, 12, 19–24, 41, 43, 45 | 13 |

Make and model (Q28) are also not planned; Q28 is counted under PR1 for its colour and type part. Many of the 53 later queries also use PR1's areas and filters, with a later PR adding the missing piece (people, appearance, alerts).

### 4.10 What the check changed in PR1

The first draft of the plan, written from the essay alone, lacked fields that cheap, common queries need. They are now in §2:

- **Stops** (`longest_stop_s`, `stops`) for dwell filters: Q29, Q56.
- **Heading** for direction filters: Q31, Q36, Q94.
- **Size filter**: Q47.
- **Ordering** by speed and duration: Q32, Q33.
- **`recorded_at`**, for questions across days and flights: Q3, Q27, Q77, Q78.
- **`/objects/stats/`**: Q72, Q73.
- **Turn pattern and path similarity** among the scene filters: Q30, Q38.

It also added three PRs the essay doesn't list: **interactions** (PR7), **people and boats** (PR9) and the **query benchmark** (PR11). And it put **cases** (PR8), which the essay describes but leaves out of its order, back in the sequence.

---

## 5. Decisions (owner, 23 Dec 2026)

1. **Backfill:** not in PR1. Videos already tracked fill the store when `/vehicles` runs again.
2. **Generic tracker:** the SORT tracker also writes to the store (§2.3).
3. **PR1 scope:** scene filters and heatmaps (the essay's step 2) are folded into PR1 (§2.5, §2.6).
4. **Not planned:** licence plates, identifying people and clothing stay out, as the essay recommends.
5. **Artifact ledger (31 Dec 2026):** a ledger PR comes next, before the synopsis. It is listed as four separate steps (§3.1) but ships as one PR.
