# Where to Look

One evening, someone asked a plain question about a drone video: "How far from the start is the pedestrian overpass across the railway track?"

For the software, it was not plain. The search service that normally answered such questions had been deleted, and its DNS name no longer resolved. A month earlier the system would have waited out its timeouts and then said, wrongly, that there was no overpass.

This time it answered in 2.3 seconds. The overpass appeared at keyframe 15, about 11.2 seconds into the flight, roughly a quarter of the way along. It returned a heatmap as proof, and the hottest spot sat on the footbridge.

That answer came from 115 commits to the main branch. Most of them were small. Few would make sense alone.

## Pixels first

We began with the oldest tools in computer vision: colour thresholds, contour moments, background subtraction, dense optical flow, homographies, DBSCAN clustering, and tiled detection with non-maximum suppression. Each routine took a NumPy array and returned JSON. Sixteen tests ran on synthetic frames. The project's URL router imported classes that did not exist, so we fixed that too.

None of it was novel. It established a habit. Every routine was a pure function with no network calls, and every test ran offline. That habit outlived everything we built on top of it.

Next came instruments. We added a commentary layer that narrated each pipeline stage and exported it through OpenTelemetry, then threaded a trace id and frame rate through every stage. Then we gave the system eyes it could swap: an ONNX detector adapter, a model-selection layer, and a catalogue that grew from 5 aerial models to 15, trained on overhead datasets such as xView, UAVDT, DIOR, HRSC2016 and SpaceNet.

## Reasoning, then a control group

Language models arrived as plug-ins, not as a rewrite. Dropping a folder into `custom_models/reasoning/` created a new inference endpoint with no other code change. An MCP server exposed the analytics as tools over JSON-RPC 2.0, so outside agents could call them.

We added Qwen, a vision-language model, three times. First as one more tool beside the existing ones. Then as a local ONNX backend, so it could run with no cloud at all. Then as a bare baseline: a 7-billion-parameter model behind Ollama, answering the same question in the same request shape as the full agentic pipeline.

The third version mattered most. A pipeline of agents is hard to judge without something to compare it against. The baseline gave us a control group.

## Deterministic answers

Some questions should not go through a language model. Where are the corners of the surveyed area? We read GPS from the drone's subtitle file, or, without it, estimated motion with ORB features and fitted a minimum-area rectangle. Which frames matter? We reused frames already stored, then indexer keyframes, then a 10-second stride, so a second call decoded nothing. Where did each vehicle go? A Kalman filter and the Hungarian algorithm, written in NumPy and SciPy, with no new dependency.

Uploads got a gate. Files over 500 MB or 30 minutes were refused. So were codecs outside an allow-list checked by ffprobe. A screen for AI-generated footage ran before anything reached storage, so a fabricated clip was never stored and never indexed.

## Finding what was never called

The chat endpoint was meant to consult a team of three agents. It consulted one. The other two were fully written and never invoked. One had zero callers anywhere in the code, so a mismatch with the pinned search SDK had sat there unnoticed.

Running it exposed the rest. When a tool call failed, no result went back to the agent service, which then re-served the same call forever. We made every call return a result. We capped each agent run at 90 seconds and 6 tool rounds, each chat turn at 75 seconds, and each tool call at 25 seconds in a bounded thread pool. One of our own fixes recreated a search agent on every request. That held a lock on the index schema and turned every chat into a 500 error. We found it only by testing against the live service.

The lesson was plain. Code that never runs cannot fail, so it cannot be trusted.

## From frames to the ground

The later work moved from describing frames to reconstructing the scene. Vehicle tracking produced annotated video: a 1080p clip returned in 210 seconds. An OpenDroneMap job built orthomosaics. A batch-job queue added cooperative cancellation and a storage layer that does not assume one cloud. It never runs the costly indexer in bulk.

Then came VGGT, a transformer that takes a set of images and predicts camera poses and dense 3D points in one forward pass. Our first run used full-precision weights and peaked at 9.4 GiB on an 8 GiB GPU. Windows spilled into shared memory, and the job looked hung for over 400 seconds. Running the aggregator in bfloat16 and dropping two unused heads cut the forward pass to 21 seconds and the peak to 5.5 GiB. The points stayed within 0.12 percent of the full-precision result. One video gave 58 keyframes and 5.51 million points.

Those points made the opening answer possible. CLIP features fused into the cloud let a text query find the overpass without the deleted search service. Inverting each camera's extrinsics with C = −Rᵀt drew the drone's flight path over the orthomosaic. The path was a back-and-forth survey, which suits loop closure in a future SLAM engine.

That engine raised a licensing question. The reference implementation depends on a non-commercial fork and a GPL-3.0 place-recognition model. At first we planned around both while staying under Apache-2.0. Its pose-graph library ships only Linux wheels, so we built a CUDA container for the whole API. The full suite passed inside it, 742 tests.

In the end we chose the place-recognition model and relicensed dvsa-api under GPL-3.0; earlier releases keep their Apache-2.0 terms. The non-commercial fork stayed out: the engine runs on Meta's VGGT with the commercial weights, and checks each loop with ORB and RANSAC. On the back-and-forth survey it cut 385 keyframes into 24 submaps in under four minutes. Without loop closure, the flight path crossed itself 27 times, against 88 for the one-pass map. Loop closure found 16 revisits, but the map came out smeared. Most loops were real places, but VGGT's pose for each pair was far from the map. Dropping loops that disagreed with the map kept 3 of them, and the smearing went away. The flight held one height, so a gate against pairs taken at different heights never fired. Loop closure works now, but it has not yet beaten the map without it.

## Closing the door

The last change was not about vision. Any signed-in user could open any video by its number, and most endpoints trusted whatever account id the browser sent. One permission class now checks that id on nine endpoints. Another user's video now returns "not found", so no one can probe which ids exist. The suite stands at 761 tests, up from 16.

Ask it about a footbridge now, and it will know where to look.
