# photo-to-3dmodel

Turn a few photos of an object, figure, or person into a textured 3D model —
**entirely on your own PC**, on a consumer GPU with as little as 8 GB VRAM
(RTX 2080 class).

No photogrammetry rig needed: a **front photo is enough to start**, and
back / left / right photos improve the result. The AI (Tencent's
[Hunyuan3D-2mv](https://github.com/Tencent-Hunyuan/Hunyuan3D-2), the only
mainstream open model purpose-trained for multi-view photo conditioning)
hallucinates whatever your photos don't show. See [RESEARCH.md](RESEARCH.md)
for why this model/architecture was chosen over the alternatives.

The app is a local web UI **plus a REST API** — the same API a future
mobile/iOS app can call (stage 2).

## Requirements

- **GPU**: NVIDIA, 8 GB VRAM or more (RTX 2080 verified compatible by design:
  the pipeline is fp16-only with standard PyTorch attention — no bf16, no
  flash-attention, both of which older cards lack)
- **RAM**: 16 GB minimum, **24–32 GB recommended** if you enable texturing
  (model weights are streamed from system RAM to fit in 8 GB VRAM)
- **Disk**: ~15 GB (Python env + model weights, downloaded on first run)
- **OS**: Windows 10/11 or Linux; `git`. Python is handled by uv (installed
  automatically by the setup script) — you don't need to install Python yourself.
- A recent NVIDIA driver (anything that supports CUDA 12.x)

## Quickstart

Dependencies are managed with [uv](https://astral.sh/uv). The setup script
installs uv automatically if you don't have it — you just run it.

```bash
# Linux / WSL
./setup.sh          # one-time: uv installs Python 3.11, PyTorch, deps + pipeline code
./run.sh            # start the server
```

```bat
:: Windows (from a normal Command Prompt)
setup.bat
run.bat
```

Under the hood, `setup.sh` runs `uv sync --extra ai` (creating a `.venv/` and
pulling the correct CUDA build of PyTorch) and `run.sh` runs
`uv run --no-sync python -m server.main`. You never have to activate a venv
or manage the PyTorch index yourself.

Then open **http://127.0.0.1:8000**, drop in a front photo (back/left/right
optional), and click **Generate 3D model**. The first generation downloads
the model weights (~5 GB) from Hugging Face — later runs start immediately.
You get a `.glb` file you can open in Blender, Windows 3D Viewer, or any
glTF viewer; it also previews right in the browser.

Good input photos: one object, centered, filling most of the frame, plain
background (automatic background removal is on by default), roughly
straight-on front/back/side angles.

### Texturing (optional, second step)

By default the app generates **untextured geometry** — that's the fast path
(~5 diffusion steps, well under 6 GB VRAM) and the right way to prove the
setup works. To also paint textures:

```bash
./setup.sh --texture    # or: setup.bat --texture
```

This compiles two small CUDA/C++ extensions **locally for your GPU** (needs
the CUDA Toolkit; on Windows also Visual Studio Build Tools with "Desktop
development with C++"). Prebuilt community wheels are typically *not* built
for RTX 20-series cards — local compilation is what makes them work.

On Windows, `setup.bat --texture` runs a preflight first: it reads the CUDA
version your installed PyTorch expects, finds the matching CUDA Toolkit and
wires up `CUDA_HOME`/PATH for you, and locates the MSVC compiler via
`vswhere` and loads `vcvars64` automatically — so the build works from a
normal terminal (no "Developer Command Prompt" needed). If either the CUDA
Toolkit or the C++ workload is genuinely missing, it prints exactly what to
install and stops instead of failing deep inside the compiler.

Then tick "Paint texture" in the UI. Expect texturing to take 10+ minutes on
an 8 GB card; the mesh is automatically decimated first (required — texture
VRAM scales with face count).

### Testing without a GPU (mock mode)

```bash
./run.sh --mock
```

Runs the identical app (UI, API, job queue, GLB output) with a placeholder
mesh generator — useful for developing the UI or the future iOS client on
any machine. The UI shows a clear "MOCK MODE" badge. If the real pipeline
can't load (missing CUDA, missing deps), the server also falls back to mock
and tells you why in the badge and in `/api/health`.

Mock mode needs none of the AI dependencies, so you can try it without the
heavy setup — just install the core deps and run:

```bash
uv sync          # core deps only (no PyTorch)
./run.sh --mock
```

## The API (what the iOS app will use)

| Endpoint | Description |
|---|---|
| `GET /api/health` | Pipeline mode, GPU info, defaults |
| `POST /api/jobs` | Submit photos, returns job id (`202`) |
| `GET /api/jobs/{id}` | Job status, stage, progress 0–1, message |
| `GET /api/jobs/{id}/model.glb` | Download the finished model |
| `GET /api/jobs` | Job history |

```bash
curl -X POST http://127.0.0.1:8000/api/jobs \
  -F front=@front.jpg -F back=@back.jpg -F left=@left.jpg \
  -F texture=false -F seed=1234
# → {"id": "20260705-193000-ab12cd", ...}

curl http://127.0.0.1:8000/api/jobs/20260705-193000-ab12cd
# → {"status": "running", "stage": "shape", "progress": 0.45, ...}

curl -O http://127.0.0.1:8000/api/jobs/20260705-193000-ab12cd/model.glb
```

`POST /api/jobs` fields: `front` (required image), `back`/`left`/`right`
(optional images), `steps`, `octree_resolution` (detail, 16–512),
`guidance_scale`, `seed`, `texture` (bool), `remove_background` (bool).
Jobs are processed one at a time (one GPU), so extra requests queue.

To reach the server from other devices on your network (e.g. an iPhone),
start it with `./run.sh --host 0.0.0.0` — but note there is no
authentication yet; keep it on a trusted network.

## Tuning

| Setting | Default | Notes |
|---|---|---|
| Variant (`--variant`) | `turbo` | Step-distilled, 5 steps. `standard` = 30 steps, slightly better; `fast` in between |
| Diffusion steps | 5 (turbo) | More steps ≈ better geometry, linear time cost |
| Octree resolution | 256 | Geometry detail. 380 for finer results (more VRAM/time) |
| Guidance scale | 5.0 | How strongly the output follows your photos |
| `--no-low-vram` | off | Disables CPU offloading — only if you have 12 GB+ VRAM |
| `P23D_MAX_FACES` | 40000 | Decimation target before texturing |

## Troubleshooting

- **Out of memory during shape generation** — lower octree resolution to
  192/128, close other GPU apps (browsers with hardware acceleration count),
  make sure you didn't pass `--no-low-vram`.
- **Out of memory / very slow during texturing** — expected pain point on
  8 GB. Reduce `P23D_MAX_FACES` (e.g. 20000). Ensure you have 24 GB+ system
  RAM for offloading.
- **Texture setup fails to compile** — you need `nvcc` (CUDA Toolkit) and,
  on Windows, VS Build Tools. Do *not* substitute downloaded wheels: they
  usually lack support for RTX 20-series (sm_75) and fail at runtime with
  "no kernel image is available".
- **"MOCK MODE" badge when you expected real generation** — hover the badge
  or check `GET /api/health` (`mock_reason`) for the exact import/CUDA error.
  Run `./run.sh --real` to see the full error and stack trace instead.
- **First run is slow to start** — it's downloading ~5 GB of weights to
  `~/.cache/huggingface`. Watch the server console for progress.
- **`uv: command not found` after setup** — the installer added uv to
  `~/.local/bin`; open a new terminal, or `export PATH="$HOME/.local/bin:$PATH"`.

## Without uv (advanced)

uv is only a convenience. If you'd rather use plain pip, the dependency
lists in `requirements.txt` / `requirements-hunyuan.txt` mirror
`pyproject.toml` — see the commented fallback commands at the top of
`requirements.txt`, then clone `vendor/Hunyuan3D-2` yourself and run
`python -m server.main`.

## License note

The app code in this repo is yours. The **model weights** are under the
[Tencent Hunyuan 3D 2.0 Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/LICENSE):
free commercial use below 1M monthly active users, but the license does
**not apply in the EU, UK, or South Korea**, and outputs may not be used to
train other AI models.

## Roadmap

- [x] Stage 1: local web app — few photos → GLB on an 8 GB GPU
- [ ] Texture-from-all-views (upstream ships a multi-view texture example;
      currently texture is conditioned on the front photo only)
- [ ] Stage 2: harden the API (auth, HTTPS) for the iOS app
- [ ] Stage 3: iOS app client
