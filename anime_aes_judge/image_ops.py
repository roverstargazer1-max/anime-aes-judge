"""Image preprocessing and backbone helpers shared by the inference stages."""

from __future__ import annotations

import json
import math
import os
import sys
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
from PIL import Image, ImageOps


TEXT_PROBES = [
    "monochrome black and white manga page with comic panels and speech bubbles",
    "anime comic page dense with Japanese or Chinese dialogue text",
    "4koma four-panel vertical comic strip with text boxes",
    "manga page with heavy halftone screentones and ink hatching",
    "clean single anime illustration with no text and no speech bubbles",
    "clean full-color digital anime illustration of a character",
    "masterpiece ultra-detailed anime key visual illustration with dramatic lighting",
    "professional pixiv anime illustration with refined brushwork and gorgeous shading",
    "high-budget visual novel CG artwork with expressive eyes and polished background",
    "soft delicate painterly anime watercolor illustration with artistic color harmony",
    "flat simple cel-shaded anime drawing with minimal shading",
    "rough unfinished pencil sketch doodle lineart illustration",
    "amateur poorly drawn anime art with bad anatomy and stiff proportions",
    "low quality blurry pixelated heavily compressed JPEG anime image",
    "generic AI-generated anime illustration with glossy plastic over-smooth shading",
    "AI art anime girl with uncanny airbrushed skin, glowing neon rimlight and repetitive face",
    "over-saturated overly shiny generic Stable Diffusion anime face",
    "authentic hand-drawn anime artist illustration with crisp intentional linework",
    "retro 1990s or 2000s classic anime art style illustration",
    "3D rendered CGI anime style character model",
    "chibi super-deformed cute cartoon character drawing",
    "character reference sheet or multiple views collage layout",
    "anime screenshot frame grab from a television episode with flat colors",
    "image with prominent artist watermark, logo, signature banner or sample stamp",
    "white blank plain minimal background portrait",
    "rich detailed atmospheric scenic background in an anime illustration",
    "explicit NSFW hentai anime illustration with uncensored nudity",
    "anime illustration with heavy mosaic censoring or black censor bars",
    "suggestive ecchi anime illustration in lingerie, swimsuit or stockings",
    "wholesome safe-for-work cute anime girl portrait",
    "sharp clean crisp high-resolution line art",
    "messy muddy smudged noisy low-contrast coloring",
]


def open_rgb_512(path: str, max_short: int = 512) -> tuple[Image.Image, int, int, int]:
    """EXIF-transpose, flatten alpha on white, downscale so short side <= max_short (never upscaled)."""
    p = Path(path)
    fbytes = p.stat().st_size
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        orig_w, orig_h = im.size
        if im.mode in ("P", "PA") or (im.mode in ("RGB", "L", "I") and "transparency" in im.info):
            im = im.convert("RGBA")
        elif im.mode in ("I;16", "I;16B", "I;16L"):
            a = (np.clip(np.asarray(im, dtype=np.int64), 0, 65535) >> 8).astype(np.uint8)
            im = Image.fromarray(a).convert("RGB")
        elif im.mode == "1":
            im = im.convert("L")
        if min(orig_w, orig_h) > max_short:
            scale = max_short / float(min(orig_w, orig_h))
            tw, th = max(1, round(orig_w * scale)), max(1, round(orig_h * scale))
            im.thumbnail((tw, th), Image.Resampling.LANCZOS, reducing_gap=3.0)
        if im.mode in ("RGBA", "LA"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            out = bg
        elif im.mode != "RGB":
            out = im.convert("RGB")
        else:
            out = im.copy()
    return out, orig_w, orig_h, fbytes


def compute_img_stats(im: Image.Image, orig_w: int, orig_h: int, fbytes: int) -> np.ndarray:
    arr = np.asarray(im, dtype=np.float32) / 255.0  # H, W, 3 RGB
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = (cmax - cmin) / np.maximum(cmax, 1e-4)

    # Hasler-Suesstrunk colorfulness
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = math.sqrt(float(rg.std() ** 2 + yb.std() ** 2)) + 0.3 * math.sqrt(float(rg.mean() ** 2 + yb.mean() ** 2))

    # Sharpness & high-frequency edge density on resized image
    gray_u8 = np.clip(luma * 255.0, 0, 255).astype(np.uint8)
    lap = cv2.Laplacian(gray_u8, cv2.CV_32F, ksize=3)
    lap_abs = np.abs(lap)
    lap_var = float(lap.var())
    lap_p95 = float(np.percentile(lap_abs, 95))
    gx = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    strong_edge_frac = float((gmag > 80.0).mean())

    # Border white / black fraction (4% frame)
    h, w = luma.shape
    bh, bw = max(1, h // 25), max(1, w // 25)
    border = np.concatenate([luma[:bh].ravel(), luma[-bh:].ravel(), luma[:, :bw].ravel(), luma[:, -bw:].ravel()])
    white_border = float((border > 0.96).mean())
    black_border = float((border < 0.04).mean())

    # Center vs border sharpness contrast + near-white canvas frac
    cy0, cy1 = h // 4, max(h // 4 + 1, 3 * h // 4)
    cx0, cx1 = w // 4, max(w // 4 + 1, 3 * w // 4)
    center_lap_ratio = float((lap_abs[cy0:cy1, cx0:cx1].mean() + 1e-3) / (lap_abs.mean() + 1e-3))

    ow, oh = max(1, orig_w), max(1, orig_h)
    mp = (ow * oh) / 1e6
    ar = ow / oh
    log_ar = math.log(ar)
    bpp = fbytes / float(ow * oh)

    return np.array([
        math.log(ow),
        math.log(oh),
        math.log(max(mp, 1e-3)),
        math.log(min(ow, oh)),
        math.log(max(ow, oh)),
        log_ar,
        abs(log_ar),
        float(oh > ow * 1.15),
        float(ow > oh * 1.15),
        float(max(ar, 1.0 / ar) > 1.85),
        math.log(max(bpp, 1e-4)),
        float(luma.mean()),
        float(luma.std()),
        float(np.percentile(luma, 5)),
        float(np.percentile(luma, 95)),
        float(sat.mean()),
        float(sat.std()),
        float((sat < 0.08).mean()),
        colorfulness,
        math.log1p(lap_var),
        math.log1p(lap_p95),
        white_border,
        black_border,
        strong_edge_frac,
        center_lap_ratio,
        float((luma > 0.96).mean()),
        float((luma < 0.05).mean()),
        float(gmag.mean()) / 255.0,
    ], dtype=np.float32)


def letterbox_448(im: Image.Image) -> np.ndarray:
    w, h = im.size
    ratio = 448.0 / max(w, h)
    nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (448, 448), (255, 255, 255))
    canvas.paste(resized, ((448 - nw) // 2, (448 - nh) // 2))
    return np.asarray(canvas, dtype=np.uint8)


def center_crop_pil(im: Image.Image, size: int) -> Image.Image:
    w, h = im.size
    if w < size or h < size:
        scale = size / float(min(w, h))
        im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.Resampling.BICUBIC)
        w, h = im.size
    left = (w - size) // 2
    top = (h - size) // 2
    return im.crop((left, top, left + size, top + size))


def bounded_map(pool: ThreadPoolExecutor, fn, items, max_in_flight: int):
    """Yield fn(item) in order while keeping at most max_in_flight futures queued/completed in RAM."""
    it = iter(items)
    pending = deque(pool.submit(fn, x) for x in islice(it, max_in_flight))
    while pending:
        fut = pending.popleft()
        nxt = next(it, None)
        if nxt is not None:
            pending.append(pool.submit(fn, nxt))
        yield fut.result()


def load_danbooru_models(root, device):
    import timm
    import torch
    from safetensors.torch import load_file
    from torch import nn

    config = json.loads((root / "backbone/config.json").read_text(encoding="utf-8"))
    encoder = timm.create_model(
        config["architecture"],
        pretrained=False,
        num_classes=config["num_classes"],
        **config["model_args"],
    )
    encoder.load_state_dict(load_file(root / "backbone/model.safetensors"))
    encoder.eval().to(device)
    checkpoint = torch.load(
        root / "aesthetic_classifier.pth", map_location="cpu", weights_only=True
    )
    if checkpoint["num_classes"] != 4:
        raise ValueError("Danbooru 评分头需要四个类别")
    hidden = checkpoint["hidden_dims"]
    head = nn.Sequential(
        OrderedDict(
            [
                ("fc1", nn.Linear(checkpoint["feature_dim"], hidden)),
                ("bn1", nn.BatchNorm1d(hidden)),
                ("relu1", nn.ReLU()),
                ("fc2", nn.Linear(hidden, hidden // 2)),
                ("bn2", nn.BatchNorm1d(hidden // 2)),
                ("relu2", nn.ReLU()),
                ("fc3", nn.Linear(hidden // 2, 4)),
            ]
        )
    )
    head.load_state_dict(
        {
            k.removeprefix("_orig_mod."): v
            for k, v in checkpoint["model_state_dict"].items()
        }
    )
    head.eval().to(device)
    return encoder, head


def get_exp16_specs(include_swin: bool = True, emphasis: str = "balanced") -> list[tuple[str, float]]:
    if emphasis == "balanced":
        specs = [
            ("so384_avg", 0.22),
            ("so384_mid23", 0.10),
            ("so384_mid18", 0.06),
            ("naflex1024", 0.19),
            ("naflex1024_mid20", 0.08),
            ("csd_crop_avg", 0.10),
            ("csd_detail", 0.07),
            ("csd_delta", 0.025),
            ("siglip_b224_avg", 0.04),
            ("silva_trunk512_silu", 0.065),
        ]
        if include_swin:
            specs.extend([("swin448_avg", 0.22), ("swin448_s2", 0.07)])
    else:  # sharp_highres
        specs = [
            ("so384_avg", 0.24),
            ("so384_mid23", 0.12),
            ("so384_mid18", 0.07),
            ("naflex1024", 0.22),
            ("naflex1024_mid20", 0.10),
            ("csd_crop_avg", 0.11),
            ("csd_detail", 0.08),
            ("csd_delta", 0.02),
            ("siglip_b224_avg", 0.03),
            ("silva_trunk512_silu", 0.06),
        ]
        if include_swin:
            specs.extend([("swin448_avg", 0.25), ("swin448_s2", 0.08)])
    return specs



def ram_gb() -> float:
    """Process RSS in GiB where available, otherwise peak RSS."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                *((name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )),
            ]

        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        current_process = ctypes.windll.kernel32.GetCurrentProcess
        current_process.argtypes = ()
        current_process.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD)
        query.restype = wintypes.BOOL
        if query(current_process(), ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / 1024 ** 3
        return float("nan")

    try:
        with open("/proc/self/status", encoding="ascii") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024 ** 3 if sys.platform == "darwin" else 1024 ** 2)
