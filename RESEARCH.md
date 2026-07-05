# Research: few-photo → 3D model on an 8 GB consumer GPU

*(July 2026. Summary of a multi-agent survey of ~30 open-source candidates,
with adversarial verification of VRAM/compatibility claims against source
code and GitHub issues.)*

## The requirements

1. A few **real photos** (ideally just front / back / side) of one object,
   figure, or person → textured 3D mesh (GLB). AI must hallucinate unseen
   regions — this is *generation*, not photogrammetry.
2. Runs locally on an older consumer GPU: **RTX 2080, 8 GB VRAM**. That card
   is Turing (sm_75): **fp16 only (no bf16)** and **flash-attention 2 does
   not support it** — both are hard filters that eliminate several
   otherwise-good options.
3. Simple to spin up; later exposed as an API for an iOS app.

## Decision: Hunyuan3D-2mv, standalone Python server

**Shape**: `tencent/Hunyuan3D-2mv` (turbo variant) — the only mainstream
open-weights model **purpose-trained to condition on 1–4 real photos**
keyed front/back/left/right. Verified at source level: fp16 by default,
plain PyTorch SDPA attention, no flash-attn anywhere, no compiled
extensions needed for shape generation. Official figure: ~6 GB VRAM
(a measured community log shows a 4.65 GB peak with fp16 + FlashVDM).

**Texture** (optional): `Hunyuan3D-Paint-v2-0-turbo` with CPU offloading.
Fits 8 GB only with offloading (needs 24 GB+ system RAM) and **mandatory
mesh decimation first** — upstream issues document VRAM scaling with face
count (one un-decimated mesh attempted a 128 GiB allocation). Requires two
CUDA/C++ extensions compiled locally: community prebuilt wheels are not
built for sm_75 and fail with "no kernel image is available" on 20-series
cards (kijai wrapper issues #120, #143).

**Architecture**: standalone FastAPI server (this repo), *not* a ComfyUI
wrapper. ComfyUI's native Hunyuan3D nodes are shape-only (no local texture
stage), the texture-capable wrapper has the Turing wheel trap above, and
ComfyUI core is GPL-3.0. A small standalone server is simpler to set up,
easier to debug, and is already the REST API stage 2 needs.

Other findings folded into the app design:

- The **front view is effectively mandatory** in the mv pipeline (upstream
  gradio app crashes without it) → the app requires it and says so.
- Never enable SageAttention on Turing (needs sm_80+); default SDPA is fine.
- Default to the **turbo** (step-distilled) variant: 5 steps instead of 30,
  which matters a lot when weights are being offloaded.
- Texture is conditioned on the front photo; upstream has an example
  multi-view texture pipeline that could be integrated later.

## Why not the alternatives

| Candidate | Verdict for this project |
|---|---|
| **TRELLIS.2 (Microsoft, Dec 2025)** | Best single-image quality today, MIT — but 24 GB official floor, bf16-first (users with Turing cards hit "requires capability (8,0), yours is (7,5)"), flash-attn default, single image only. |
| **TRELLIS 1 + low-VRAM fork** (IgorAherne, fp16, 8 GB) | Closest runner-up; MIT. Its multi-image mode is a tuning-free hack though — noticeably weaker view fidelity than 2mv's *trained* multi-view conditioning; heavy compiled-dependency stack (spconv, kaolin, nvdiffrast…). Good plan B. |
| **Hunyuan3D-2.1** (PBR textures) | Better quality but 10 GB shape / 21 GB texture official floors, no multi-view checkpoint ever released (repo issue #143). Viable later as an "HQ mode" via community 8 GB builds. |
| **TripoSR / Stable Fast 3D / SPAR3D** (Stability) | Fast and light, but single-image only and feed-forward-tier quality (blurry hallucinated backs). SF3D/SPAR3D also hardcode bf16 autocast — needs patching on Turing. |
| **TripoSG, Direct3D-S2, Hi3DGen, PartCrafter, Step1X-3D** | Geometry-only and/or single-image and/or >8 GB floors (Direct3D-S2: 10 GB min — its "8 GPU" claim is about *training*; Step1X-3D: 27 GB). |
| **DUSt3R / MASt3R / VGGT / Fast3R** (photo reconstruction) | Wrong tool: they estimate *visible* geometry only — 3 photos give a partial point cloud with holes, no unseen-region hallucination, no texture baking. Front↔back photo pairs share ~zero overlap, which breaks their matching. Several are non-commercial licensed. |
| **InstantMesh / Unique3D / Wonder3D / Era3D / CRM / LGM** | 2024 generation, superseded in quality; mostly single-image, >8 GB in practice, dormant repos, or hostile licenses (Era3D AGPL, Zero123++ weights CC-BY-NC). |
| **ComfyUI wrapping** | Native nodes: shape-only. kijai wrapper (adds texture): prebuilt rasterizer wheels lack sm_75. ComfyUI-3D-Pack: community treats it as legacy; chronic install failures. Reasonable escape hatch, unnecessary complexity for a single-purpose app. |
| **Hunyuan3D-2.5 / 3.x, Sparc3D** | Not open source (hosted API only / never released). |

## VRAM plan on the RTX 2080 (8 GB)

| Stage | VRAM | Mitigation in this app |
|---|---|---|
| Shape (2mv turbo, fp16) | ~5–6 GB | fp16 + FlashVDM + CPU offload + chunked VAE decode (`num_chunks=20000`) |
| Mesh cleanup | CPU | pymeshlab (floaters, degenerate faces, decimate to 40k faces) |
| Texture paint | ~6–8 GB, slow | CPU offload (`enable_model_cpu_offload`), decimation **before** painting, off by default |

Known residual risks: no first-hand public report of the *exact*
2080+texture combo (shape is well-attested; texture numbers come from the
maintainer-documented 6 GB floors of the offloading builds), and 2mv was
trained mostly on clean canonical renders — casual photos with perspective
or inconsistent scale may degrade geometry. Both are exactly what stage 1
is meant to test cheaply.

## Key sources

- https://github.com/Tencent-Hunyuan/Hunyuan3D-2 — README VRAM figures, `gradio_app.py`, `examples/shape_gen_multiview.py`, license
- Upstream issues: #270 (decimate before texturing), #302 (8 GB OOM without offload), #362 (dense-mesh texturing pathologies)
- https://github.com/kijai/ComfyUI-Hunyuan3DWrapper/issues/143, /120 — sm_75 wheel incompatibility
- https://github.com/deepbeepmeep/Hunyuan3D-2GP — 6 GB profile reference for offloading behavior
- https://github.com/YanWenKun/Hunyuan3D-2-WinPortable — documented 8 GB Turing (RTX 2080) support incl. texture, 24 GB RAM floor
- https://github.com/microsoft/TRELLIS.2 — 24 GB requirement; visualbruno/ComfyUI-Trellis2 issue #77 — Turing bf16 failure
- https://github.com/IgorAherne/trellis-stable-projectorz — fp16/8 GB TRELLIS fork (plan B)
