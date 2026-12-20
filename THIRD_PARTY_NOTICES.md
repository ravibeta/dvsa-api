# Third-party notices

dvsa-api is licensed under the GNU General Public License, version 3 only (GPL-3.0-only; see
`LICENSE`). Copyright 2026 Ravi Beta. Releases before this change were licensed under the Apache
License 2.0, and copies obtained under those terms keep them. This file lists third-party
code and models that dvsa-api **redistributes** (copies in this repository) or **downloads at run
time** for optional features, with links to their origins. Run-time downloads are not part of this
repository; whoever enables the feature accepts the upstream terms.

## VGGT 3D reconstruction + semantic map (`/api/v1/videos/vggt-slam/`, optional, `VGGT_ALLOWED`)

### Redistributed in this repository (modified)
| Component | Origin | License | Where |
|---|---|---|---|
| semantic-vggt-slam scripts (Nitai Shah, ECEN 689, Texas A&M University) | <https://github.com/Nitai7846/semantic-vggt-slam> @ `d2367570d99bd2990da5215bb83e8cb1c312aff7` | Apache-2.0 | `core/vggt_slam/scripts/extract_dense_clip.py`, `query_and_visualize.py`, `navigation_pipeline.py` (merged from `step_1_floor.py` and `step_2_create_grid.py`). The license text is in `core/vggt_slam/scripts/LICENSE-semantic-vggt-slam`, and the changes are listed in `core/vggt_slam/scripts/LINEAGE.md`. |

### Downloaded at run time (not redistributed)
| Component | Origin | License | Notes |
|---|---|---|---|
| VGGT model code | <https://github.com/facebookresearch/vggt> | VGGT License | Commercial use permitted except military applications, subject to Meta's Acceptable Use Policy. |
| VGGT weights `facebook/VGGT-1B-Commercial` (default `DVSA_VGGT_CHECKPOINT`) | <https://huggingface.co/facebook/VGGT-1B-Commercial> | VGGT License | Gated: request access on Hugging Face and provide `HF_TOKEN`. |
| VGGT weights `facebook/VGGT-1B` | <https://huggingface.co/facebook/VGGT-1B> | **CC-BY-NC-4.0 (non-commercial)** | Not the default. Attribution does not permit commercial use; use only for non-commercial evaluation. |
| semantic-vggt-slam `scripts/lift_and_fuse.py` | <https://github.com/Nitai7846/semantic-vggt-slam> | Apache-2.0 | Executed from the downloaded checkout. |
| OpenAI CLIP code + `ViT-L/14` weights | <https://github.com/openai/CLIP> | MIT | Installed via `requirements/vggt.txt`; weights are downloaded by `clip.load`. |
| Open3D | <https://github.com/isl-org/Open3D> | MIT | pip dependency. |

### Citations
- Wang et al., *VGGT: Visual Geometry Grounded Transformer*, CVPR 2025. <https://github.com/facebookresearch/vggt>
- Shah, *Semantic VGGT-SLAM: Open-Vocabulary 3D Maps with Language-Guided Navigation*, 2026. <https://github.com/Nitai7846/semantic-vggt-slam>
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021. <https://github.com/openai/CLIP>

### Engine `slam` (`DVSA_VGGT_ENGINE=slam`): downloaded at run time
| Component | Origin | License | Notes |
|---|---|---|---|
| VGGT-SLAM 2.0 (`vggt_slam` package) | <https://github.com/MIT-SPARK/VGGT-SLAM> @ `35327ac28b7d193df9ccc39ba6346052bb6f1207` (`DVSA_VGGT_SLAM_REF`) | BSD-2-Clause | Imported from the downloaded checkout; `core/vggt_slam/scripts/reconstruct_slam.py` adapts its `main.py` loop and patches it at run time (see `LINEAGE.md`). |
| SALAD loop closure (`salad` package) | <https://github.com/Dominic101/salad> @ `33ca9c0ca1e10cbb21efc0d6a5fcb6d45688e42d` (`DVSA_SALAD_REF`), a fork of <https://github.com/serizba/salad> | GPL-3.0 | Imported from the downloaded checkout. |
| SALAD checkpoint `dino_salad.ckpt` | <https://github.com/serizba/salad/releases/tag/v1.0.0> | GPL-3.0 (released with the repository) | Downloaded into torch hub's checkpoint folder. |
| DINOv2 ViT-B/14 code + weights | <https://github.com/facebookresearch/dinov2> | Apache-2.0 | Loaded by SALAD through `torch.hub`. |
| GTSAM (`gtsam-develop`, SL(4) factors) | <https://github.com/borglab/gtsam> | BSD-3-Clause | pip dependency (`docker/vggt/Dockerfile`). |
| PyTorch Lightning, PyTorch Metric Learning, termcolor | <https://github.com/Lightning-AI/pytorch-lightning>, <https://github.com/KevinMusgrave/pytorch-metric-learning>, <https://github.com/termcolor/termcolor> | Apache-2.0, MIT, MIT | pip dependencies (`requirements/vggt-slam.txt`). |

Not used: MIT-SPARK's VGGT fork <https://github.com/MIT-SPARK/VGGT_SPARK> (CC-BY-NC-4.0) and the
non-commercial `facebook/VGGT-1B` weights that VGGT-SLAM's setup installs; the engine runs on Meta's
VGGT and `DVSA_VGGT_CHECKPOINT` instead. VGGT code and weights are never distributed with dvsa-api:
the VGGT License's use restrictions (no military use, Acceptable Use Policy) apply to whoever
downloads them, separately from dvsa-api's GPL-3.0 terms.

Citations: Maggio et al., *VGGT-SLAM: Dense RGB SLAM Optimized on the SL(4) Manifold*, 2025;
Izquierdo and Civera, *Optimal Transport Aggregation for Visual Place Recognition* (SALAD), CVPR 2024.

## Orthomosaic (`/api/v1/videos/orthomosaic/`, optional)
| Component | Origin | License | Notes |
|---|---|---|---|
| OpenDroneMap (`opendronemap/odm` image) | <https://github.com/OpenDroneMap/ODM> | AGPL-3.0 | Pulled by the operator and run as a separate container; not redistributed. |
| Docker CLI (static binary) | <https://download.docker.com/linux/static/stable/> | Apache-2.0 | Installed in `docker/vggt/Dockerfile` to start the OpenDroneMap container. |

The DJI flight record reader (`core/azure/dji_flight_log.py`) is written for dvsa-api from the
record layout documented by dji-log-parser (<https://github.com/lvauvillier/dji-log-parser>, MIT);
no code is copied from it.

## Chat prompt-injection safeguards (`/api/v1/videos/chat/`, `/baseline-test/`)
| Component | Origin | License | Notes |
|---|---|---|---|
| StackOne Defender (`stackone-defender`) | <https://github.com/StackOneHQ/defender-py> | Apache-2.0 | Pattern detector and bundled ONNX classifier (`minilm-multihead-v5`, fine-tuned from `sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0), run locally on CPU. |
| ONNX Runtime (`onnxruntime`) | <https://github.com/microsoft/onnxruntime> | MIT | Runs the Defender classifier. |
| Hugging Face Tokenizers (`tokenizers`) | <https://github.com/huggingface/tokenizers> | Apache-2.0 | Tokenizer for the Defender classifier. |

## Local chat retrieval when Azure search is unreachable (`core/local_rag`, optional, `DVSA_LOCAL_RAG`)
| Component | Origin | License | Notes |
|---|---|---|---|
| pgvector (`pgvector/pgvector:pg17` image) | <https://github.com/pgvector/pgvector> | PostgreSQL License | Vector store, run as the `pgvector` service in `docker-compose.vggt.yml`; not bundled. |
| PostgreSQL | <https://www.postgresql.org/> | PostgreSQL License | Base of the pgvector image. |
| BAAI `bge-small-en-v1.5` (ONNX) | <https://huggingface.co/BAAI/bge-small-en-v1.5> | MIT | Text embeddings, downloaded from the Hugging Face Hub at first use and run locally on CPU. |
| `huggingface_hub` | <https://github.com/huggingface/huggingface_hub> | Apache-2.0 | Model download. |
| Qwen2.5-VL-7B-Instruct (`qwen2.5vl:7b`) and Qwen2.5-7B-Instruct (`qwen2.5:7b-instruct`) | <https://github.com/QwenLM> | Apache-2.0 | Keyframe captions and answers, served by a separate Ollama install; not bundled. |

## Vehicle tracking (`/api/v1/videos/vehicles/`, optional)
| Component | Origin | License |
|---|---|---|
| Ultralytics YOLO + weights | <https://github.com/ultralytics/ultralytics> | AGPL-3.0 |
