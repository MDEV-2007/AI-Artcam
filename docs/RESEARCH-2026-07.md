# Research review & architecture decisions — 2026-07

Web-grounded review of currently-maintained (≤2 yr) open-source CV for the
photo→ArtCAM-vector problem, with a **critical** verdict per option. This
supplements `ARCHITECTURE.md`; it does not replace the working pipeline.

> **Environment note:** the latest brief says Python 3.12; our actual box is
> **Python 3.14 + torch 2.12.1+cu126, RTX 4060 8 GB**. Everything built so far
> runs on 3.14. Model choices below respect the 8 GB / local / no-paid-API /
> **no-dataset / no-finetune** constraints.

---

## The central demand, answered honestly

> *"I don't want edge detection. I want AI to understand the ornament and
> redraw it like a professional ArtCAM designer would."*

As lead engineer I have to be blunt about three things:

1. **No free, pretrained model does faithful ornament→vector "reconstruction."**
   The image→SVG models that exist (StarVector, LIVE, VectorArk) target *logos,
   icons, clip-art* — clean, low-complexity graphics. On a dense photographic
   carving they either collapse detail or hallucinate primitives. They are the
   wrong tool for reproducing a *specific customer's* door.

2. **Generative "redraw" (ControlNet / Flux / diffusion) invents geometry.**
   It will produce a *plausible* ornament, not *this* ornament. For CNC where the
   client wants their exact door, a redraw that shifts curves is worse than
   useless — it's a liability. Generative redraw is acceptable only as an optional
   *stylisation* step a human verifies, never as the source of truth.

3. **"Reconstruct, don't extract" is achievable in ONE physically-grounded way
   without a dataset: use 3D structure.** A carving is *geometry*; wood grain,
   shadow and reflection are *not*. If we estimate **depth / surface normals**
   from the photo, real grooves have varying normals while flat grain does not —
   so we can keep carving lines and reject texture *by physics, not by luck*.
   This is the honest interpretation of "the AI understands the carving," and it
   is the single most valuable upgrade the research points to.

**Ceiling reminder:** with no dataset and no finetuning, we are assembling
pretrained foundation models + classical geometry. Realistic auto quality stays
in the 60–80 % band on good input; true 95 % still needs the paired
photo→DXF dataset you can harvest from your own ArtCAM jobs.

---

## Findings by category (maintained repos only)

### Depth / surface normals — **adopt (highest new value)**
- **Depth Anything V2** (NeurIPS 2024) — `DepthAnything/Depth-Anything-V2`.
  Monocular depth foundation model; vit-s/b/l checkpoints. vit-s runs easily on
  8 GB. Depth → separates raised carving from flat background/grain.
- **Metric3D v2** — `YvanYin/Metric3D`. Zero-shot metric depth **and surface
  normals** from one image. Normals are exactly the carving-vs-grain discriminator.
- **NormalBae / DSINE** — also available via `controlnet_aux` (NormalBaeDetector).
- **Verdict:** add a **Depth/Normal stage** that produces a carving-confidence
  mask to gate the edge map. This is the research-backed answer to
  "wood texture becomes contour" (our #1 failure).

### Edge / line-art — **upgrade available**
- **TEED** (ICCV-2023-W) — `xavysp/TEED`. Tiny (~0.1 M params), sharp thin edges;
  same author as DexiNed. Available through `controlnet_aux.teed` (no big download).
- **Anyline** — `TheMistoAI/ComfyUI-Anyline`. Built on TEED; marketed as
  "fast, accurate, **detailed** line detection," praised for detail + texture
  fidelity. It's a ComfyUI preprocessor but the underlying Mteed model is usable.
- **Verdict:** offer **TEED** as an alternative to PiDiNet (PiDiNet = cleaner but
  drops fine detail; TEED = more detail). Expose as a config switch; pick per panel.

### Image→vector (SVG) — **reject for primary path**
- **StarVector** (`joanrod/star-vector`, RLRF follow-up NeurIPS 2025), **LIVE**,
  **VectorArk** — impressive on graphics/logos, GPU-heavy (StarVector is a
  multi-B-param VLM — won't fit 8 GB comfortably and mis-serves dense ornament).
- **Verdict:** keep **Potrace + centerline + Bézier fitting** for faithful
  geometry. Revisit optimisation-based vectorization (DiffVG/LIVE) later only for
  smoothing, not for "understanding."

### Segmentation — **keep / extend**
- **SAM2** (`facebookresearch/sam2`) — promptable, best boundaries; for
  interactive per-panel selection. **U²-Net** (in use) for auto background.
- **Verdict:** U²-Net now (done); SAM2 for click-to-pick panels later.

### Super-res / restoration — **conditional**
- **Real-ESRGAN** (`xinntao/Real-ESRGAN`) — sharpen soft phone photos before edges.

---

## Decision: evolve, don't restart

Our 5-module pipeline (Segment → Normalize → Deep-Edge → Binarize → Vectorize) is
already close to the best achievable under these constraints; the research
**validates** it and adds two upgrades rather than replacing it:

```
Photo
 → Segment (U²-Net)                     [done]
 → Normalize (deglare/flat/guided/CLAHE)[done]
 → Depth+Normal carving gate (NEW ⭐)    Depth-Anything-V2 / Metric3D normals
 → Deep-Edge (PiDiNet | TEED NEW)        controlnet_aux
 → Binarize (hysteresis)                [done]
 → Vectorize (centerline | potrace + Bézier) [done]
 → Topology repair / DXF / SVG          [done]
```

**Next implementation targets (in order):**
1. **TEED edge option** — small, no big download, immediate detail upgrade.
2. **Depth/Normal carving-gate stage** — Depth Anything V2 (vit-s). The real
   "understand the structure" step; needs a model download (ask first).
3. Perspective correction (pre-segment) + SAM2 interactive panels.
4. Wire the whole pipeline into the web UI (make it usable).

## Sources
- Depth Anything V2 — https://github.com/DepthAnything/Depth-Anything-V2
- Metric3D v2 — https://github.com/YvanYin/Metric3D
- TEED — https://github.com/xavysp/TEED
- Anyline — https://github.com/TheMistoAI/ComfyUI-Anyline
- StarVector — https://github.com/joanrod/star-vector
- SAM2 — https://github.com/facebookresearch/sam2
- Real-ESRGAN — https://github.com/xinntao/Real-ESRGAN
