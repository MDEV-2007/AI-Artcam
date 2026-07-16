# AI ArtCAM — Engineering Architecture Document

**Version:** 1.0
**Target platform:** Windows, Python 3.14, NVIDIA RTX 4060 Laptop (8 GB VRAM)
**Constraint:** 100% local, open-source only, no paid/cloud APIs
**Status:** design + staged implementation

---

## 0. Honest goal statement (read this first)

The stated business target is **"95%+ usable output"** from photos of carved wooden
doors/panels. As the lead engineer I must be explicit about what is and isn't
achievable, because designing for a fantasy target produces bad engineering.

**The core difficulty is information loss, not model weakness.** A photo of a 3D
relief carving under uneven light encodes depth only through shadow. A shadow edge
can be a real groove *or* just lighting — that distinction is sometimes physically
absent from the pixels. No model can perfectly recover geometry that was never
cleanly captured. A human tracer does not "extract" the pattern; they *redraw* it
using prior knowledge of what the ornament should be.

### Realistic, staged quality targets

| Input type | Realistic auto quality | Notes |
|---|---|---|
| Flat line drawing / stencil / vector-like art | **90–98%** | Near-solved; classical + Potrace already strong |
| Straight-on, evenly lit, single carved panel | **65–85%** | New AI pipeline shines here |
| Angled, mixed lighting, full-door photo (e.g. `door.jpg`) | **45–70%** | Big jump from ~30%, but human review still needed |
| Arbitrary phone photo, glare/plastic wrap/clutter | **30–55%** | Fundamentally hard; triage + human-in-the-loop |

**True 95% on hard photos requires a domain-specific fine-tuned model** trained on
an annotated dataset of the exact ornament styles you serve (see §14). That dataset
is the real competitive moat. Everything before that is about **minimizing manual
ArtCAM cleanup time**, which is the actual value proposition.

**Design principle:** every stage is a *human-assisted accelerator*, not a magic
button. The UI always allows correction. We optimize expected cleanup-minutes-saved,
not a vanity accuracy number.

---

## 1. Complete software architecture

Two-plane design:

- **Inference core** (`aiartcam/`): a staged, model-driven pipeline. Pure Python,
  each stage is a pluggable module with a typed interface. Stages can be toggled.
- **Application layer** (`app/`): FastAPI web service + review UI (existing),
  extended to drive the new core and expose per-stage previews for human correction.

```
                         ┌─────────────────────────────────────────┐
   Photo ─────────────►  │            INFERENCE CORE                │
                         │  triage → SR → segment → normalize →     │
                         │  edge(DL) → binarize → vectorize →       │
                         │  topology → export                        │
                         └───────────────┬─────────────────────────┘
                                         │  SVG + DXF + per-stage previews
                         ┌───────────────▼─────────────────────────┐
                         │   APP LAYER (FastAPI + review UI)        │
                         │   human-in-the-loop correction, download │
                         └──────────────────────────────────────────┘
```

**Model execution policy (8 GB constraint):** models run **sequentially**, one
loaded at a time, VRAM freed between stages (`torch.cuda.empty_cache()`), all in
**fp16**. We never hold SAM2 + Real-ESRGAN + edge net resident simultaneously.

---

## 2. AI pipeline (stage by stage)

Each stage lists: **Why · Model choice · Alternatives · VRAM · Speed (est.) ·
Difficulty · Expected quality contribution.** Speeds are rough estimates for a
~1500 px image on RTX 4060 fp16; they must be benchmarked (§33), not trusted blindly.

### Stage 0 — Input triage & framing
- **Why:** reject unusable input early; locate the door/panel; crop clutter (floor,
  wall, hands). Garbage-in prevention is the highest-ROI stage.
- **Model:** **Florence-2-base** (detection/grounding, caption) or **GroundingDINO**
  (open-vocabulary "wooden carved panel"). Florence-2-base is lighter.
- **Alternatives:** plain aspect/contour heuristics (cheap fallback).
- **VRAM:** Florence-2-base ~1.5–2 GB fp16. GroundingDINO ~2–3 GB.
- **Speed:** ~0.3–0.8 s. **Difficulty:** medium.
- **Contribution:** removes background-noise contours at the source.

### Stage 1 — Super-resolution (conditional)
- **Why:** phone photos are often soft; carving detail needs resolution. Only run if
  input < ~1200 px on the short side or blurriness metric is high.
- **Model:** **Real-ESRGAN** (x2/x4, `realesr-general` or anime6B for line-like).
- **Alternatives:** Lanczos upscale (free, no VRAM) when SR not needed.
- **VRAM:** ~2–3 GB at x2 with tiling; use tiling to stay under 8 GB.
- **Speed:** ~1–3 s tiled. **Difficulty:** low–medium.
- **Contribution:** sharper edges downstream; skip when unnecessary (adds artifacts).

### Stage 2 — Semantic segmentation (isolate the carving)
- **Why:** separate ornament regions from background, frame, plastic wrap, floor.
  This is what kills 90% of the false contours in the old pipeline.
- **Models:**
  - **U²-Net** — automatic salient-object / background removal. Tiny (4.7 MB "small"
    or 176 MB full), fast, no prompt. Great default.
  - **SAM2** — promptable, best-in-class boundaries; user clicks a panel → exact mask.
    Ideal for the human-in-the-loop panel-by-panel workflow (§20).
- **Alternatives:** GrabCut (classical, weak on this).
- **VRAM:** U²-Net <1 GB. SAM2 (hiera-small/large) ~2.5–4 GB fp16.
- **Speed:** U²-Net ~0.2 s. SAM2 ~0.5–1.5 s/prompt. **Difficulty:** U²-Net low, SAM2 medium.
- **Contribution:** **largest single accuracy gain.** Confines all later work to
  actual carving pixels.

### Stage 3 — Illumination / shadow / reflection / wood-texture normalization
- **Why:** flatten lighting, suppress wood grain and glare so edges = carving, not texture.
- **Method (mostly classical — deep not required and cheaper):**
  1. **Flat-field**: divide by large-sigma Gaussian background (removes low-freq lighting).
  2. **Shadow softening**: retinex / homomorphic filtering (log-FFT high-pass).
  3. **Reflection/glare**: inpaint saturated highlight mask (plastic wrap).
  4. **Wood-grain suppression**: edge-preserving smoothing — **guided filter** or
     **bilateral**, or **structure-texture decomposition** (RTV: Relative Total
     Variation) to keep structure, drop grain. RTV is the strong choice here.
- **Alternatives (deep):** learned shadow removal (e.g. BMNet-style) — heavier, optional.
- **VRAM:** ~0 (CPU/OpenCV) for classical path. **Speed:** ~0.3–1 s. **Difficulty:** medium.
- **Contribution:** directly attacks "grain/shadow/reflection → contour" failures.

### Stage 4 — Deep edge / carving-boundary detection (the core)
- **Why:** replace adaptive-threshold. A learned edge detector produces *semantic*
  boundaries and ignores wood grain, which threshold cannot.
- **Primary model:** **PiDiNet** — lightweight, near real-time, clean thin edges.
  Best quality/VRAM/speed on a 4060.
- **High-quality alternative:** **DexiNed** — sharper, thinner, object-contour edges;
  slower, more VRAM. Use as "quality" toggle.
- **Legacy/baseline:** **HED** — 2015, thicker edges, well-understood; good sanity baseline.
- **VRAM:** PiDiNet <1 GB, DexiNed ~2–3 GB, HED ~1–2 GB (fp16).
- **Speed:** PiDiNet ~0.1–0.3 s, DexiNed ~0.5–1 s. **Difficulty:** medium.
- **Output:** edge *probability* map [0,1], not a hard mask.
- **Contribution:** the qualitative jump over the old threshold pipeline.

### Stage 5 — Binarization & morphological cleanup
- **Why:** turn the probability map into clean bilevel line-work.
- **Method:** **hysteresis thresholding** (high/low, like Canny but on the DL map) →
  morphological close (gap fill) → open (despeckle) → remove small connected
  components by area/length. Optionally NMS/edge-thinning before this.
- **VRAM:** 0. **Speed:** ~0.1 s. **Difficulty:** low.
- **Contribution:** controls the detail↔noise trade-off with far cleaner input than before.

### Stage 6 — Vectorization (two selectable engines)
- **Why:** produce CNC geometry. Different CNC operations want different geometry.
- **Engine A — Potrace (region → smooth Bézier outlines):** best for filled ornament
  silhouettes / profiling & pocketing. Produces smooth curves, not stair-stepped.
  (`pypotrace`, or the `potrace` CLI.)
- **Engine B — Skeleton centerline (single-stroke paths):** for V-carve / engraving
  centerlines. `skimage.skeletonize` → graph-walk → polyline (existing `centerline.py`,
  upgraded to feed on the DL edge mask instead of XDoG).
- **Curve fitting:** fit **Bézier / B-spline** to polylines (Schneider's algorithm or
  least-squares) for smooth, low-node curves.
- **VRAM:** 0. **Speed:** ~0.2–1 s. **Difficulty:** medium (curve fitting).
- **Contribution:** smooth, machinable curves vs. jagged double-outlines.

### Stage 7 — Topology correction & vector optimization
- **Why:** raw vectors have spurs, duplicates, gaps, near-collinear noise.
- **Method:** spur pruning (remove short dead-end branches), duplicate/overlap merge,
  endpoint snapping & gap bridging (distance threshold), **Douglas-Peucker /
  Visvalingam–Whyatt** simplification, junction reconstruction, optional symmetry
  restoration (mirror halves for symmetric panels). Use **shapely** for robust geometry ops.
- **VRAM:** 0. **Speed:** ~0.2–0.5 s. **Difficulty:** medium–high.
- **Contribution:** the difference between "needs 30 min cleanup" and "needs 5 min."

### Stage 8 — Export (SVG + DXF, ArtCAM-ready)
- **Why:** deliver files ArtCAM/Carveco/Vectric import cleanly.
- **Method:** **ezdxf** → LWPOLYLINE for polylines, **SPLINE** for fitted Béziers,
  layered (PANEL / BORDER / DETAIL), **millimetre units**, real-world scaling from a
  user-supplied panel width, closed vs open path semantics preserved. SVG mirror for
  browser preview. DXF R2010/ASCII for max compatibility.
- **VRAM:** 0. **Speed:** <0.2 s. **Difficulty:** low–medium.

### Stage 9 — Human-in-the-loop review
- **Why:** accept reality — the operator fixes the last 10–40%. Make that fast.
- **Method:** per-stage preview in the web UI; toggle stages; adjust thresholds live;
  SAM2 click-to-refine panels; delete/keep layers before DXF export.

---

## 3. Data flow

```
photo.jpg
  → [0 triage]      → crop, panel boxes            (Florence-2 / GroundingDINO)
  → [1 SR?]         → upscaled RGB                  (Real-ESRGAN, conditional)
  → [2 segment]     → carving mask + panel masks    (U²-Net / SAM2)
  → [3 normalize]   → flat, de-shadowed, de-grained (OpenCV/RTV)
  → [4 edge DL]     → edge probability map [0,1]     (PiDiNet / DexiNed)
  → [5 binarize]    → clean bilevel line mask        (hysteresis + morphology)
  → [6 vectorize]   → polylines / Bézier paths       (Potrace / skeleton+fit)
  → [7 topology]    → optimized vector graph          (shapely)
  → [8 export]      → SVG (preview) + DXF (ArtCAM)     (ezdxf)
  → [9 review]      → human correction → final DXF
```

Each arrow is cached to disk (`outputs/<job>/stageN.*`) so re-runs re-execute only
changed stages, and the UI can show any intermediate.

---

## 4. Folder structure

```
AI Artcam/
  aiartcam/                 # NEW inference core (installable package)
    __init__.py
    config.py               # dataclass configs per stage, device, dtype
    pipeline.py             # orchestrator: runs stages, caches, frees VRAM
    stages/
      s0_triage.py
      s1_superres.py
      s2_segment.py
      s3_normalize.py
      s4_edges.py
      s5_binarize.py
      s6_vectorize.py
      s7_topology.py
      s8_export.py
    models/                 # thin loader wrappers (download, fp16, onnx/trt)
      base.py               # ModelRunner ABC: load/infer/free
      pidinet.py
      dexined.py
      u2net.py
      sam2.py
      realesrgan.py
      florence.py
    geometry/
      curves.py             # Bézier/B-spline fitting
      simplify.py           # DP / Visvalingam
      topology.py           # spurs, merge, snap, symmetry
      dxf.py                # ezdxf writer
      svg.py
    utils/
      gpu.py                # device, empty_cache, autocast helpers
      imgio.py
      timing.py
    weights/                # downloaded model files (gitignored)
  app/                      # existing FastAPI app, rewired to aiartcam
    main.py
    static/index.html
  docs/
    ARCHITECTURE.md         # this file
  tests/
    test_geometry.py
    test_dxf.py
    test_pipeline_smoke.py
    fixtures/
  outputs/                  # per-job stage cache (gitignored)
  requirements.txt
  requirements-ml.txt       # heavy ML deps, separate
```

---

## 5. Python package list

Core (already present): `opencv-python`, `numpy`, `scikit-image`, `ezdxf`,
`fastapi`, `uvicorn`, `pillow`, `python-multipart`, `scipy`.

ML / new:
```
torch, torchvision            # already: 2.12.1+cu126, CUDA OK
onnxruntime-gpu               # ONNX inference (CUDA EP)
onnx
huggingface_hub               # model download (Florence-2, SAM2)
transformers                  # Florence-2
timm                          # backbones for some edge/seg nets
shapely                       # robust vector topology
pypotrace  (or potrace CLI)   # region → bézier
kornia                        # optional GPU image ops (guided filter etc.)
```
Optional/perf: `tensorrt` (+ `torch-tensorrt`), `pycuda`. `openvino` is Intel-oriented
(CPU/iGPU) — low priority with an NVIDIA GPU; keep only as CPU fallback.

---

## 6. Model list (roles & sizes)

| Model | Role | Approx size | fp16 VRAM |
|---|---|---|---|
| Florence-2-base | triage/detect | ~0.5 GB | ~1.5–2 GB |
| GroundingDINO (alt) | open-vocab detect | ~0.7 GB | ~2–3 GB |
| Real-ESRGAN (general x2) | super-res | ~65 MB | ~2–3 GB tiled |
| U²-Net (full) | bg/salient seg | ~176 MB | <1 GB |
| SAM2 (hiera-small) | promptable seg | ~0.2–0.9 GB | ~2.5–4 GB |
| PiDiNet | edge (primary) | ~3–10 MB | <1 GB |
| DexiNed | edge (quality) | ~35 MB | ~2–3 GB |
| HED | edge (baseline) | ~56 MB | ~1–2 GB |
| ControlNet (optional, §later) | generative redraw | ~1.4 GB | ~4–6 GB |

All fit the 4060 **one at a time** in fp16. ControlNet + SD is the tightest; use only
in the optional "generative clean-redraw" experiment (changes the pattern — see risk §0).

---

## 7. GitHub repositories & 8. download links

> ⚠️ **Verify before downloading.** I list the canonical repos from knowledge; exact
> release-asset URLs change. During implementation we fetch via `huggingface_hub` /
> official release pages, and I will state filename + size and ask before downloading
> (per download policy). Never pull weights from unofficial mirrors.

- PiDiNet — `github.com/hellozhuo/pidinet`
- DexiNed — `github.com/xavysp/DexiNed`
- HED — `github.com/s9xie/hed` (orig.), many PyTorch reimpls
- U²-Net — `github.com/xuebinqin/U-2-Net`
- SAM2 — `github.com/facebookresearch/sam2` (weights on HF `facebook/sam2-*`)
- Florence-2 — HF `microsoft/Florence-2-base` / `-large`
- GroundingDINO — `github.com/IDEA-Research/GroundingDINO`
- Real-ESRGAN — `github.com/xinntao/Real-ESRGAN`
- ControlNet — `github.com/lllyasviel/ControlNet`
- Potrace — `potrace.sourceforge.net`; Python `github.com/tatarize/potracer` (pure-py) or `pypotrace`

---

## 9. Installation commands

```bash
# core (done)
pip install opencv-python numpy scikit-image ezdxf fastapi "uvicorn[standard]" pillow python-multipart scipy

# ml (torch already present: 2.12.1+cu126)
pip install onnxruntime-gpu onnx huggingface_hub transformers timm shapely kornia
pip install potracer            # pure-python potrace (no build deps on Windows)

# optional perf
pip install torch-tensorrt      # if/when TensorRT path is built
```

Model weights → `aiartcam/weights/` via `huggingface_hub.hf_hub_download` or official
release URLs, resolved at first run with an explicit confirm prompt.

---

## 10–15. Performance & optimization strategy

- **10/12 GPU/Torch:** fp16 everywhere (`torch.autocast`), `model.eval()`,
  `torch.inference_mode()`, `channels_last`, `torch.compile` where stable on 3.14.
- **11 CUDA:** pin the single-model-resident policy; `empty_cache()` + `gc.collect()`
  between stages; cap Real-ESRGAN/SAM2 with **tiling** to bound peak VRAM.
- **13 ONNX:** export PiDiNet/DexiNed/U²-Net to ONNX; run via `onnxruntime-gpu`
  (CUDA EP). Removes Python/torch overhead, ~1.3–2× faster, lower VRAM.
- **14 TensorRT:** convert the hot edge model ONNX → TRT fp16 engine for max
  throughput. High setup cost; do **after** the pipeline works end-to-end. Not a
  day-1 task.
- **15 Memory:** 8 GB is the binding constraint. Rules: one heavy model at a time,
  fp16, tile large inputs, downscale working resolution to ~1500–2000 px, free
  aggressively, prefer ONNX runtime for smaller footprint.

**Do NOT premature-optimize.** Order: correct pipeline → benchmark → ONNX the
bottleneck → TensorRT only if still too slow.

---

## 16–19. Preprocessing details (Stage 3 expanded)

- **16 Preprocessing:** color→gray or luminance, denoise (bilateral/NLM), resize policy.
- **17 Shadow removal:** homomorphic filtering (FFT, attenuate low-freq illumination) +
  flat-field; optional learned shadow matte if classical insufficient.
- **18 Reflection/glare:** detect near-saturated regions → mask → inpaint (Telea/NS) so
  plastic-wrap glare doesn't become edges.
- **19 Wood-texture suppression:** **RTV structure-texture decomposition** (keeps large
  structure, discards periodic grain) — the key technique; guided filter as lighter alt.

---

## 20–23. Ornament extraction core

- **20 Semantic ornament segmentation:** U²-Net auto mask, or SAM2 per-panel prompts;
  process each panel independently at high res (best detail; sidesteps whole-door scale).
- **21 Carving edge detection:** PiDiNet/DexiNed on the normalized, masked panel.
- **22 Centerline generation:** upgrade existing skeleton graph-walk to consume the DL
  edge mask; prune by branch length; keep single-stroke topology.
- **23 Curve fitting:** fit cubic Béziers (Schneider) / B-splines to polylines; tolerance-
  driven; large node reduction with smooth machinable output.

---

## 24–31. Vector back-end

- **24 Bézier optimization:** merge segments, minimize control points under error bound.
- **25 Polyline simplification:** Douglas–Peucker + Visvalingam (area-based) for organic curves.
- **26 Gap filling:** endpoint proximity + tangent continuity → bridge broken strokes.
- **27 Topology correction:** spur removal, T/Y junction repair, dedup, snapping (shapely).
- **28 Vector optimization:** layer assignment, orientation, closed-path detection, dedupe.
- **29 SVG generation:** grouped paths, mm viewBox, for browser preview.
- **30 DXF generation:** ezdxf; LWPOLYLINE + SPLINE; layers; mm; R2010 ASCII.
- **31 ArtCAM compatibility:** ASCII DXF, mm units, no exotic entities, closed polylines
  for regions, separate engraving vs profile layers; validate by re-reading with ezdxf.

---

## 32. Error recovery

- Per-stage try/except with typed failures; on model failure fall back to the classical
  path (existing `enhance.py`/`centerline.py`) so the user always gets *some* output.
- Input validation (format, size, blur, resolution) with actionable messages.
- Deterministic seeds; stage cache lets a failed late stage re-run without redoing SR/seg.

---

## 33. Performance benchmark (to be measured, not assumed)

Build `tests/bench.py`: run the full pipeline on a fixture set, record per-stage
latency + peak VRAM (`torch.cuda.max_memory_allocated`) + output vector counts.
Establish a baseline before any ONNX/TensorRT work. **Estimated** full-pipeline time
per panel on 4060 fp16: ~3–8 s (torch), target ~1.5–3 s after ONNX.

---

## 34–37. Dataset & fine-tuning (the real path to 95%)

- **34 Dataset collection:** photograph your own produced doors/panels + their known
  ground-truth vectors (you already make them in ArtCAM!). This paired
  (photo → clean DXF) data is gold and unique to you.
- **37 Annotation:** semi-auto — run current pipeline, correct in ArtCAM, save the
  corrected vector as label. Every real job becomes a training sample.
- **36 Training pipeline:** fine-tune the edge model (PiDiNet/DexiNed) on
  (panel image → carving-edge map) pairs; later a segmentation head for ornament classes.
- **35 Fine-tuning strategy:** start from pretrained weights, low LR, augment
  (lighting, wood tone, blur, perspective) to generalize across photo conditions.

This loop — *every customer job improves the model* — is what eventually reaches 95%
on your specific ornament domain. No off-the-shelf model will.

---

## 38. Evaluation metrics

- **Vector-level:** Chamfer distance / Hausdorff between predicted and ground-truth
  polylines; precision/recall of matched curve length (ODS/OIS-style for edges).
- **Practical (the one that matters):** measured **operator cleanup minutes** per panel
  vs. from-scratch. Track it per job; it's the true KPI.

---

## 39. Testing strategy

- Unit tests: geometry (curve fit round-trip, simplification bounds), DXF read-back
  validity, topology ops on synthetic graphs.
- Smoke test: full pipeline on a fixture panel completes and emits valid DXF.
- Regression: golden outputs on fixtures; fail if vector count / metrics drift.
- Model tests are integration-only (weights required), marked `@pytest.mark.gpu`.

---

## 40. Production deployment

- Single-box local service (FastAPI + uvicorn) — matches the "local only" constraint.
- Job queue (in-proc or `arq`/`rq`) so GPU work serializes and the UI stays responsive.
- Model weights cached on disk; lazy-load per stage; health/VRAM endpoint.
- Packaged run script; optional PyInstaller/embedded-Python bundle for the operator PC.
- Later: batch mode (folder of photos → folder of DXF) for shop throughput.

---

## Implementation order (build sequence)

Modules are built one at a time, each production-ready (types, errors, tests) before
the next. Proposed order (value-first, de-risking the biggest wins early):

1. **`aiartcam` scaffold** — package, config dataclasses, `ModelRunner` base, GPU utils, stage cache, pipeline orchestrator (no models yet; wraps existing classical path).
2. **Stage 2 — Segmentation (U²-Net)** — biggest accuracy lever; background/panel isolation.
3. **Stage 4 — Deep edges (PiDiNet)** — the core upgrade over threshold.
4. **Stage 3 — Normalization (RTV/flat-field/de-glare)** — feed clean input to edges.
5. **Stage 6/7 — Vectorize + topology** — Potrace + upgraded centerline + shapely cleanup.
6. **Stage 8 — DXF/SVG export hardening** — ArtCAM validation, layers, splines.
7. **Stage 2b — SAM2 interactive** + **Stage 0 triage** + **Stage 1 SR** (conditional).
8. **Optimization** — ONNX the bottleneck, then TensorRT if needed.
9. **Dataset loop + fine-tuning** — long-term, ongoing.

Each step is testable and independently improves output, so value ships continuously.
```
