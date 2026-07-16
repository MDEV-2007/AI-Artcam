"""
AI ArtCAM — web server.

Foydalanuvchi rasm yuklaydi, parametrlarni sozlaydi, natijani darhol ko'radi
va DXF (ArtCAM) / SVG faylni yuklab oladi.
"""

from __future__ import annotations

import base64
import io
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .centerline import CenterlineParams, process_centerline
from .enhance import EnhanceParams, enhance
from .pipeline import Params, process

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = BASE_DIR.parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_MB = 15

app = FastAPI(title="AI ArtCAM", version="0.1.0")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.post("/api/process")
async def api_process(
    image: UploadFile = File(...),
    method: str = Form("threshold"),
    block_size: int = Form(25),
    c_value: int = Form(10),
    canny_low: int = Form(50),
    canny_high: int = Form(150),
    invert: bool = Form(False),
    close_gaps: int = Form(3),
    min_area: int = Form(40),
    simplify: float = Form(1.5),
    target_width_mm: float = Form(0.0),
) -> JSONResponse:
    data = await image.read()
    if not data:
        raise HTTPException(400, "Bo'sh fayl.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Fayl {MAX_UPLOAD_MB} MB dan katta.")

    params = Params(
        method=method,
        block_size=block_size,
        c_value=c_value,
        canny_low=canny_low,
        canny_high=canny_high,
        invert=invert,
        close_gaps=close_gaps,
        min_area=min_area,
        simplify=simplify,
        target_width_mm=target_width_mm,
    )

    t0 = time.perf_counter()
    try:
        result = process(data, params)
    except ValueError as e:
        raise HTTPException(400, str(e))
    elapsed = round((time.perf_counter() - t0) * 1000)

    token = uuid.uuid4().hex[:12]
    (OUTPUT_DIR / f"{token}.dxf").write_bytes(result.dxf)
    (OUTPUT_DIR / f"{token}.svg").write_text(result.svg, encoding="utf-8")

    binary_b64 = base64.b64encode(result.binary_png).decode("ascii")
    return JSONResponse({
        "token": token,
        "svg": result.svg,
        "binary_png": f"data:image/png;base64,{binary_b64}",
        "stats": {**result.stats, "elapsed_ms": elapsed},
    })


@app.post("/api/enhance")
async def api_enhance(
    image: UploadFile = File(...),
    flat_sigma: int = Form(25),
    clahe_clip: float = Form(2.5),
    unsharp: float = Form(1.0),
    denoise: int = Form(5),
    xdog_p: float = Form(20.0),
    xdog_eps: float = Form(0.5),
    xdog_phi: float = Form(12.0),
) -> JSONResponse:
    data = await image.read()
    if not data:
        raise HTTPException(400, "Bo'sh fayl.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Fayl {MAX_UPLOAD_MB} MB dan katta.")

    params = EnhanceParams(
        flat_sigma=flat_sigma,
        clahe_clip=clahe_clip,
        unsharp=unsharp,
        denoise=denoise,
        xdog_p=xdog_p,
        xdog_eps=xdog_eps,
        xdog_phi=xdog_phi,
    )
    t0 = time.perf_counter()
    try:
        out = enhance(data, params)
    except ValueError as e:
        raise HTTPException(400, str(e))
    elapsed = round((time.perf_counter() - t0) * 1000)

    token = uuid.uuid4().hex[:12]
    variants = {}
    for key in ("lineart", "enhanced", "flat"):
        (OUTPUT_DIR / f"{token}_{key}.png").write_bytes(out[key])
        b64 = base64.b64encode(out[key]).decode("ascii")
        variants[key] = f"data:image/png;base64,{b64}"

    w, h = out["size"]
    return JSONResponse({
        "token": token,
        "variants": variants,
        "stats": {"width_px": w, "height_px": h, "elapsed_ms": elapsed},
    })


@app.post("/api/centerline")
async def api_centerline(
    image: UploadFile = File(...),
    denoise: int = Form(9),
    close_gaps: int = Form(3),
    min_branch: int = Form(25),
    simplify: float = Form(2.0),
    target_width_mm: float = Form(0.0),
) -> JSONResponse:
    data = await image.read()
    if not data:
        raise HTTPException(400, "Bo'sh fayl.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"Fayl {MAX_UPLOAD_MB} MB dan katta.")

    params = CenterlineParams(
        enhance=EnhanceParams(denoise=denoise),
        close_gaps=close_gaps,
        min_branch=min_branch,
        simplify=simplify,
        target_width_mm=target_width_mm,
    )
    t0 = time.perf_counter()
    try:
        result = process_centerline(data, params)
    except ValueError as e:
        raise HTTPException(400, str(e))
    elapsed = round((time.perf_counter() - t0) * 1000)

    token = uuid.uuid4().hex[:12]
    (OUTPUT_DIR / f"{token}.dxf").write_bytes(result.dxf)
    (OUTPUT_DIR / f"{token}.svg").write_text(result.svg, encoding="utf-8")

    skel_b64 = base64.b64encode(result.skeleton_png).decode("ascii")
    return JSONResponse({
        "token": token,
        "svg": result.svg,
        "skeleton_png": f"data:image/png;base64,{skel_b64}",
        "stats": {**result.stats, "elapsed_ms": elapsed},
    })


@app.get("/download/{token}.{ext}")
def download(token: str, ext: str) -> FileResponse:
    if ext not in {"dxf", "svg"}:
        raise HTTPException(404, "Noma'lum format.")
    if not token.isalnum():
        raise HTTPException(400, "Noto'g'ri token.")
    path = OUTPUT_DIR / f"{token}.{ext}"
    if not path.exists():
        raise HTTPException(404, "Fayl topilmadi.")
    media = "application/dxf" if ext == "dxf" else "image/svg+xml"
    return FileResponse(path, media_type=media, filename=f"artcam_{token}.{ext}")


@app.get("/download-png/{token}/{key}")
def download_png(token: str, key: str) -> FileResponse:
    if key not in {"lineart", "enhanced", "flat"}:
        raise HTTPException(404, "Noma'lum variant.")
    if not token.isalnum():
        raise HTTPException(400, "Noto'g'ri token.")
    path = OUTPUT_DIR / f"{token}_{key}.png"
    if not path.exists():
        raise HTTPException(404, "Fayl topilmadi.")
    return FileResponse(path, media_type="image/png",
                        filename=f"artcam_{key}_{token}.png")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
