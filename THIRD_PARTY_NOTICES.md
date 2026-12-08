# Third-party notices

dvsa-api is licensed under the Apache License 2.0 (see `LICENSE`). This file lists third-party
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

### Planned (not included): engine `slam`
- VGGT-SLAM 2.0 (MIT-SPARK, BSD-2): <https://github.com/MIT-SPARK/VGGT-SLAM>. Its VGGT fork <https://github.com/MIT-SPARK/VGGT_SPARK> is CC-BY-NC-4.0, so it will not be used.
- SALAD loop closure (GPL-3.0): <https://github.com/serizba/salad>. Adopting it requires relicensing dvsa-api; that decision is tracked separately.

## Vehicle tracking (`/api/v1/videos/vehicles/`, optional)
| Component | Origin | License |
|---|---|---|
| Ultralytics YOLO + weights | <https://github.com/ultralytics/ultralytics> | AGPL-3.0 |
