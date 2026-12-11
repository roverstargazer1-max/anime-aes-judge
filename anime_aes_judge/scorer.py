"""Standalone CLI scorer for Anime Aesthetic Judge using only visual features.

Supports scoring a single image, a directory (recursive), or a text/CSV manifest of image paths
in three operating modes:
  --mode auto  : (DEFAULT) 2-stage cascade — scores all images with the fast 5-backbone ensemble,
                 then escalates only boundary-band ([cutoff-0.50, cutoff+0.60]), extreme aspect
                 ratio (>1.85), or dense comic/manga pages to PixAI-Tagger-v1.0 (1008px) full
                 6-backbone review. Skips ~70% of PixAI-1008 compute with virtually identical
                 7-point decisions to full mode.
  --mode full  : 6-backbone champion ensemble on 100% of images (outputs Top-5 PixAI tags for all).
  --mode fast  : 5-backbone lightweight ensemble on 100% of images (0% PixAI-1008).

Strictly bounded CPU prefetch queue, cv2.setNumThreads(0), outer chunk streaming (--chunk-size),
and optional VRAM residency (auto-enabled on >=10 GB GPUs; pass --low-vram to unload per chunk)
keep RAM flat and multi-chunk throughput high.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
cv2.setNumThreads(0)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors import safe_open
from safetensors.torch import load_file

from . import ASSETS_DIR
from .image_ops import (
    TEXT_PROBES,
    bounded_map,
    center_crop_pil,
    compute_img_stats,
    get_exp16_specs,
    letterbox_448,
    load_danbooru_models,
    open_rgb_512,
    ram_gb,
)
from .architectures import (
    CrossModalityTransformerJudge,
    FiLMResOrdinalMLP,
    GatedMultiBranchJudge,
    TIER5_CUTS,
    l2_norm_np,
    raw_to_score_10,
)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".tif", ".tiff", ".avif"}
FLIP_SET = {"siglip_b224", "csd_crop", "swin448", "so384"}
TIER_LABELS = ("1-3", "4-5", "6", "7", "8-10")


def collect_inputs(inp: Path) -> list[Path]:
    if inp.is_file():
        suf = inp.suffix.lower()
        if suf in IMG_EXTS:
            return [inp.resolve()]
        if suf == ".csv":
            with inp.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                return []
            col = "path" if "path" in rows[0] else next(iter(rows[0]))
            return [Path(r[col]).resolve() for r in rows if r.get(col)]
        return [Path(ln.strip()).resolve() for ln in inp.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    if inp.is_dir():
        return sorted(p.resolve() for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    raise FileNotFoundError(f"Input not found: {inp}")


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float64), -25.0, 25.0)))


def safe_logit(p: np.ndarray, clip_p: float = 1e-5) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), clip_p, 1.0 - clip_p)
    return np.log(pc / (1.0 - pc))


class Silva:
    def __init__(self, model_path: Path, device: str):
        sd = load_file(str(model_path))
        self.knots = sd["cal_lat_knots"].numpy(), sd["cal_score_knots"].numpy()
        self.params = {k: v.to(device) for k, v in sd.items() if k.endswith((".weight", ".bias"))}
        self.device = device

    def _forward(self, x: torch.Tensor, act):
        p = self.params
        x = F.layer_norm(x.float(), (1152,), p["norm.weight"], p["norm.bias"])
        x = act(F.linear(x, p["trunk.0.weight"], p["trunk.0.bias"]))
        h512 = act(F.linear(x, p["trunk.3.weight"], p["trunk.3.bias"]))
        h256 = act(F.linear(h512, p["trunk.6.weight"], p["trunk.6.bias"]))
        lat = F.linear(h256, p["head.latent.weight"], p["head.latent.bias"]).squeeze(-1)
        return lat, h512, h256

    def trunks(self, x):
        _, h512, h256 = self._forward(torch.as_tensor(x, device=self.device), F.silu)
        return tuple(t / t.norm(dim=1, keepdim=True).clamp_min(1e-8) for t in (h512, h256))

    def scores_and_trunks(self, x):
        gel = self._forward(x, F.gelu)[0]
        sil, h512, h256 = self._forward(x, F.silu)
        gel, sil = torch.stack((gel, sil)).cpu().numpy()
        scores = np.stack((gel, np.interp(gel, *self.knots), sil, np.interp(sil, *self.knots)), axis=1)
        trunks = tuple(t / t.norm(dim=1, keepdim=True).clamp_min(1e-8) for t in (h512, h256))
        return scores.astype(np.float32), *trunks


def _rgb_512(path: str):
    """Same decode and filters as open_rgb_512, without two full RGB copies."""
    with Image.open(path) as im:
        if im.mode == "RGB" and "transparency" not in im.info and im.getexif().get(274, 1) == 1:
            im.load()  # Preserve Pillow's full-resolution JPEG decode before thumbnail().
            w, h = im.size
            if min(w, h) > 512:
                scale = 512 / float(min(w, h))
                im.thumbnail((max(1, round(w * scale)), max(1, round(h * scale))),
                             Image.Resampling.LANCZOS, reducing_gap=3.0)
            return im, w, h, os.stat(path).st_size
    return open_rgb_512(path, max_short=512)


def _swin_attention(self, x, mask=None):
    """WD-SwinV2 cosine attention with a bounded FP32 logit workspace."""
    bw, tokens, channels = x.shape
    if self.q_bias is None:
        qkv = self.qkv(x)
    else:
        bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
        if self.qkv_bias_separate:
            qkv = self.qkv(x).add_(bias)
        else:
            qkv = F.linear(x, self.qkv.weight, bias)
    q, k, v = qkv.reshape(bw, tokens, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    q = F.normalize(q, dim=-1)
    kt = F.normalize(k, dim=-1).transpose(-2, -1)
    scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
    table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
    relative = table[self.relative_position_index.view(-1)].view(tokens, tokens, -1)
    relative = 16 * torch.sigmoid(relative.permute(2, 0, 1).contiguous())
    windows = mask.shape[0] if mask is not None else 1
    step = max(1, 512 // windows) * windows

    def attend(start, end):
        logits = (q[start:end] @ kt[start:end]).float()
        logits.mul_(scale).add_(relative.unsqueeze(0))
        if mask is not None:
            logits.view(-1, windows, self.num_heads, tokens, tokens).add_(mask[None, :, None])
        probs = self.attn_drop(self.softmax(logits))
        del logits
        return (probs @ v[start:end]).transpose(1, 2).reshape(end - start, tokens, channels)

    if bw <= step:
        out = attend(0, bw)
    else:
        out = torch.empty((bw, tokens, channels), dtype=v.dtype, device=v.device)
        for start in range(0, bw, step):
            end = min(start + step, bw)
            out[start:end] = attend(start, end)
    return self.proj_drop(self.proj(out))


def _load_ricecake(model_dir: Path):
    """Load the pinned upstream helper without altering sys.path or claiming 'scorer'."""
    spec = importlib.util.spec_from_file_location("_anime_aes_judge_ricecake", model_dir / "scorer.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the Ricecake scorer from --models-dir")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _vision_dtype(device: str) -> torch.dtype:
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16


def _vision_encoder_layers(model):
    """Return encoder layers across transformers versions with or without a nested vision_model."""
    return getattr(model, "vision_model", model).encoder.layers


def _has_naflex_fast_path(proc) -> bool:
    if not (
        getattr(proc, "backend", None) == "torchvision"
        and getattr(proc, "patch_size", None) == 16
        and getattr(proc, "do_resize", False)
        and getattr(proc, "do_normalize", False)
        and getattr(proc, "do_rescale", False)
        and tuple(getattr(proc, "image_mean", ())) == tuple(getattr(proc, "image_std", ())) == (0.5,) * 3
        and getattr(proc, "rescale_factor", None) == 1.0 / 255.0
        and hasattr(proc, "process_image")
        and hasattr(proc, "resize")
        and hasattr(proc, "resample")
    ):
        return False
    try:
        from transformers.image_utils import SizeDict  # noqa: F401
        from transformers.models.siglip2.image_processing_siglip2 import get_image_size_for_max_num_patches  # noqa: F401
    except ImportError:
        return False
    return True


class BackbonePool:
    """Lazy-loading backbone cache supporting resident mode (>=10 GB VRAM) or low-VRAM staged unload."""

    def __init__(self, models_dir: Path, device: str, resident: bool, pixai_meta: dict | None, amp_dtype: torch.dtype | None = None):
        self.models_dir = models_dir
        self.device = device
        self.resident = resident
        self.pixai_meta = pixai_meta
        self.amp_dtype = _vision_dtype(device) if amp_dtype is None else amp_dtype
        self.s1 = None
        self.s2 = None
        self.pix = None
        self.rc = None
        self._silva = None
        self.load_seconds = 0.0

    @property
    def silva(self):
        if self._silva is None:
            self._silva = Silva(self.models_dir / "evaluation" / "silva" / "model.safetensors", self.device)
        return self._silva

    def get_s1(self):
        if self.s1 is None:
            t0 = time.perf_counter()
            from transformers import AutoTokenizer, SiglipModel
            rc_dir = self.models_dir / "evaluation" / "ricecake"
            rc_scorer = _load_ricecake(rc_dir)

            sig_tok = AutoTokenizer.from_pretrained(str(self.models_dir / "siglip"), local_files_only=True)
            sig_full = SiglipModel.from_pretrained(str(self.models_dir / "siglip"), local_files_only=True, dtype=self.amp_dtype, attn_implementation="sdpa").eval().to(self.device)
            with torch.inference_mode():
                if sig_tok.pad_token_id is None:
                    sig_tok.pad_token_id = 0
                t_inp = sig_tok([p.lower() for p in TEXT_PROBES], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(self.device)
                t_out = sig_full.get_text_features(**t_inp)
                text_feat = F.normalize((t_out.pooler_output if hasattr(t_out, "pooler_output") else t_out).float(), dim=-1)
                logit_scale = sig_full.logit_scale.exp().float()
                logit_bias = sig_full.logit_bias.float()
            sig_vis = sig_full.vision_model
            del sig_full.text_model

            with torch.device("meta"):
                csd = rc_scorer.CSDStyle()
            csd_state = load_file(str(rc_dir / "csd" / "csd_vit_l_style_fp32.safetensors"))
            csd.load_state_dict(csd_state, strict=True, assign=True)
            del csd_state
            csd = csd.eval().to(self.device)
            csd_mean = torch.tensor(rc_scorer.CLIP_MEAN, device=self.device).view(1, 3, 1, 1)
            csd_std = torch.tensor(rc_scorer.CLIP_STD, device=self.device).view(1, 3, 1, 1)

            swin, dan_head = load_danbooru_models(self.models_dir / "danbooru", self.device)
            swin.eval()
            dan_head.eval()
            from timm.models.swin_transformer_v2 import WindowAttention
            class InplaceWindowAttention(WindowAttention):
                forward = _swin_attention

            for module in swin.modules():
                if type(module) is WindowAttention:
                    module.__class__ = InplaceWindowAttention
            self.s1 = (sig_vis, text_feat, logit_scale, logit_bias, csd, csd_mean, csd_std, swin, dan_head)
            self.rc = (
                rc_scorer,
                rc_scorer.load_head(rc_dir / "heads" / "aesthetic.safetensors"),
                rc_scorer.load_head(rc_dir / "heads" / "watermark.safetensors"),
            )
            self.load_seconds += time.perf_counter() - t0
        return self.s1

    def release_s1(self):
        if not self.resident and self.s1 is not None:
            self.s1 = None
            torch.cuda.empty_cache()

    def get_s2(self):
        if self.s2 is None:
            t0 = time.perf_counter()
            from transformers import AutoImageProcessor, Siglip2VisionModel, SiglipVisionModel
            m384 = SiglipVisionModel.from_pretrained(str(self.models_dir / "evaluation" / "silva-vision"), local_files_only=True, dtype=self.amp_dtype, attn_implementation="sdpa").eval().to(self.device)
            proc_naf = AutoImageProcessor.from_pretrained(str(self.models_dir / "evaluation" / "ricecake-siglip2" / "vision"), local_files_only=True)
            m_naf = Siglip2VisionModel.from_pretrained(str(self.models_dir / "evaluation" / "ricecake-siglip2" / "vision"), local_files_only=True, dtype=self.amp_dtype, attn_implementation="sdpa").eval().to(self.device)
            self.s2 = (m384, proc_naf, m_naf)
            self.load_seconds += time.perf_counter() - t0
        return self.s2

    def release_s2(self):
        if not self.resident and self.s2 is not None:
            self.s2 = None
            torch.cuda.empty_cache()

    def get_pixai(self):
        if self.pix is None:
            t0 = time.perf_counter()
            assert self.pixai_meta is not None
            from transformers import AutoModel
            pix_dir = self.models_dir / "pixai"
            tag_ids_t = torch.tensor(self.pixai_meta["tag_ids"], device=self.device, dtype=torch.long)
            pm = AutoModel.from_pretrained(str(pix_dir), local_files_only=True, trust_remote_code=True, dtype=self.amp_dtype).eval().to(self.device)
            sub_w = pm.head.weight.index_select(0, tag_ids_t).detach().clone()
            sub_b = pm.head.bias.index_select(0, tag_ids_t).detach().clone()
            del pm.head  # free unused 30,877-class linear head (~63 MB VRAM)
            self.pix = (pm, sub_w, sub_b, bool(self.pixai_meta["use_minus1"]), int(self.pixai_meta["corner_v"]))
            self.load_seconds += time.perf_counter() - t0
        return self.pix

    def release_pixai(self):
        if not self.resident and self.pix is not None:
            self.pix = None
            torch.cuda.empty_cache()

    def close(self):
        self.s1 = None
        self.s2 = None
        self.pix = None
        self._silva = None
        torch.cuda.empty_cache()


def _prefetched(paths, batch_size, workers, prepare, device, *, cpu_fields=()):
    """Double-buffer host and device inputs on a dedicated H2D stream."""
    compute = torch.cuda.current_stream(device)
    transfer = torch.cuda.Stream(device=device)
    host_slots = [{}, {}]
    device_slots = [{}, {}]
    copied = [None, None]
    consumed = [None, None]

    with ThreadPoolExecutor(max_workers=workers) as pool, ThreadPoolExecutor(max_workers=1) as loader:
        rows = bounded_map(pool, prepare, paths, max_in_flight=batch_size + workers)
        sizes = iter(enumerate(min(batch_size, len(paths) - i) for i in range(0, len(paths), batch_size)))

        def stage(slot, count):
            pinned = host_slots[slot]
            cuda = device_slots[slot]
            if copied[slot] is not None:
                copied[slot].synchronize()
            batch = list(islice(rows, count))
            data = {}
            with torch.cuda.stream(transfer), torch.inference_mode():
                if consumed[slot] is not None:
                    transfer.wait_event(consumed[slot])
                for key in batch[0]:
                    values = [row[key] for row in batch]
                    first = values[0]
                    if key in cpu_fields:
                        data[key] = torch.stack(values) if torch.is_tensor(first) else np.stack(values)
                        continue
                    if key not in pinned:
                        sample = first if torch.is_tensor(first) else torch.from_numpy(np.empty_like(first))
                        pinned[key] = torch.empty((batch_size, *sample.shape), dtype=sample.dtype, pin_memory=True)
                        cuda[key] = torch.empty(pinned[key].shape, dtype=sample.dtype, device=device)
                    host = pinned[key][:count]
                    if torch.is_tensor(first):
                        torch.stack(values, out=host)
                    else:
                        np.stack(values, out=host.numpy())
                    data[key] = cuda[key][:count]
                    data[key].copy_(host, non_blocking=True)
                ready = transfer.record_event()
            copied[slot] = ready
            return data, ready, slot

        def submit(spec):
            return loader.submit(stage, spec[0] % 2, spec[1]) if spec is not None else None

        next_batch = submit(next(sizes, None))
        try:
            while next_batch is not None:
                data, ready, slot = next_batch.result()
                next_batch = submit(next(sizes, None))
                compute.wait_event(ready)
                for t in data.values():
                    if torch.is_tensor(t) and t.is_cuda:
                        t.record_stream(compute)
                yield data
                consumed[slot] = compute.record_event()
        finally:
            # On an exception, keep the pinned buffers alive until the last copy completes.
            loader.shutdown(wait=True, cancel_futures=True)
            transfer.synchronize()


_BASE_DIMS = {
    "siglip_b224": 768, "siglip_b224_flip": 768,
    "siglip_b224_text_probes": len(TEXT_PROBES),
    "csd_crop": 768, "csd_crop_flip": 768, "csd_detail": 768,
    "swin448": 1024, "swin448_flip": 1024, "swin448_s2": 512,
    "danbooru_aes_logits": 4,
    "so384": 1152, "so384_flip": 1152, "so384_mid18": 1152, "so384_mid23": 1152,
    "naflex1024": 1152, "naflex1024_mid20": 1152,
}
_FP32_FEATURES = {"siglip_b224_text_probes", "danbooru_aes_logits"}


def _s1_forward(models, data, out, off, bs, amp_dtype: torch.dtype):
    sig_vis, text_feat, logit_scale, logit_bias, csd, csd_mean, csd_std, swin, dan_head = models
    for start in range(0, len(data["s224"]), bs):
        b = min(bs, len(data["s224"]) - start)
        src = slice(start, start + b)
        dst = slice(off + start, off + start + b)

        def pixels(name):
            return data[name][src].permute(0, 3, 1, 2).float().div_(255.0)

        s_in = (pixels("s224") - 0.5) / 0.5
        sb = sig_vis(pixel_values=torch.cat([s_in, s_in.flip(3)], dim=0).to(amp_dtype)).pooler_output.float()
        sb_o, sb_f = sb[:b], sb[b:]
        out["siglip_b224"][dst] = sb_o
        out["siglip_b224_flip"][dst] = sb_f
        out["siglip_b224_text_probes"][dst] = (F.normalize(sb_o, dim=-1) @ text_feat.T) * logit_scale + logit_bias

        cc_n = (pixels("cc") - csd_mean) / csd_std
        cd_n = (pixels("cd") - csd_mean) / csd_std
        with torch.autocast("cuda", torch.float16, cache_enabled=False):
            co = csd(torch.cat([cc_n, cc_n.flip(3), cd_n], dim=0))
        out["csd_crop"][dst] = co[:b]
        out["csd_crop_flip"][dst] = co[b:2 * b]
        out["csd_detail"][dst] = co[2 * b:]

        sw_in = (pixels("sw").flip(1) - 0.5) / 0.5
        with torch.autocast("cuda", amp_dtype):
            x_o = swin.layers[2](swin.layers[1](swin.layers[0](swin.patch_embed(sw_in))))
            s2_feat = x_o.mean(dim=(1, 2) if x_o.ndim == 4 else 1)
            sw_o = swin.head.global_pool(swin.norm(swin.layers[3](x_o))).float()
            sw_f = swin.head.global_pool(swin.forward_features(sw_in.flip(3))).float()
            aes = 0.5 * (dan_head(sw_o).float() + dan_head(sw_f).float())
        out["swin448"][dst] = sw_o
        out["swin448_flip"][dst] = sw_f
        out["swin448_s2"][dst] = s2_feat
        out["danbooru_aes_logits"][dst] = aes
        out["img_stats"][dst] = data["stats"][src]


class _Stage2:
    def __init__(self, models, amp_dtype: torch.dtype):
        self.m384, self.proc_naf, self.m_naf = models
        self.amp_dtype = amp_dtype
        self.dst = None
        self.mask = None
        self.byte_patches = _has_naflex_fast_path(self.proc_naf)
        l384 = _vision_encoder_layers(self.m384)
        naf = _vision_encoder_layers(self.m_naf)
        self.hooks = [
            l384[17].register_forward_hook(self._pool("so384_mid18")),
            l384[22].register_forward_hook(self._pool("so384_mid23")),
            naf[19].register_forward_hook(self._pool("naflex1024_mid20", masked=True)),
        ]

    def _pool(self, key, masked=False):
        def hook(_layer, _inputs, output):
            if self.dst is not None:
                dst, out = self.dst
                hidden = (output[0] if isinstance(output, tuple) else output).float()
                if masked:
                    mask = self.mask.float().unsqueeze(-1)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
                else:
                    pooled = hidden.mean(dim=1)
                out[key][dst] = pooled
        return hook

    def prepare(self, im):
        x384 = np.asarray(im.resize((384, 384), Image.Resampling.BILINEAR), dtype=np.uint8)
        if self.byte_patches:
            return {"x384": x384, **_naflex_byte_patches(self.proc_naf, im)}
        naf = self.proc_naf(images=im, max_num_patches=1024, return_tensors="pt")
        return {
            "x384": x384, "pixel_values": naf["pixel_values"][0].to(self.amp_dtype),
            "pixel_attention_mask": naf["pixel_attention_mask"][0],
            # The HF embedding code needs these sizes as Python integers.
            "spatial_shapes": naf["spatial_shapes"][0],
        }

    def forward(self, data, out, off, bs):
        for start in range(0, len(data["x384"]), bs):
            b = min(bs, len(data["x384"]) - start)
            src = slice(start, start + b)
            dst = slice(off + start, off + start + b)
            x384 = data["x384"][src].permute(0, 3, 1, 2).float().div_(255.0)
            x384 = ((x384 - 0.5) / 0.5).to(self.amp_dtype)
            self.dst = (dst, out)
            out["so384"][dst] = self.m384(pixel_values=x384).pooler_output
            self.dst = None
            out["so384_flip"][dst] = self.m384(pixel_values=x384.flip(3)).pooler_output
            self.dst = (dst, out)
            self.mask = data["pixel_attention_mask"][src]
            pixels = data["pixel_values"][src]
            if self.byte_patches:
                # Torchvision's fused rescale and normalization uses 127.5 for
                # both mean and std. Padding is zero *after* normalization.
                pixels = ((pixels.float() - 127.5) / 127.5).to(self.amp_dtype)
                pixels.masked_fill_(~self.mask.bool().unsqueeze(-1), 0)
            out["naflex1024"][dst] = self.m_naf(
                pixel_values=pixels, pixel_attention_mask=self.mask,
                spatial_shapes=data["spatial_shapes"][src],
            ).pooler_output
            self.dst = self.mask = None

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.dst = self.mask = None


def _naflex_byte_patches(proc, im):
    from transformers.image_utils import SizeDict
    from transformers.models.siglip2.image_processing_siglip2 import get_image_size_for_max_num_patches

    h, w = get_image_size_for_max_num_patches(im.height, im.width, 16, 1024)
    x = proc.resize(proc.process_image(im), SizeDict(height=h, width=w), proc.resample)
    ph, pw = h // 16, w // 16
    n = ph * pw
    patches = np.empty((1024, 768), dtype=np.uint8)
    patches[:n] = x.numpy().reshape(3, ph, 16, pw, 16).transpose(1, 3, 2, 4, 0).reshape(n, 768)
    patches[n:] = 0
    mask = np.zeros(1024, dtype=np.int32)
    mask[:n] = 1
    return {"pixel_values": patches, "pixel_attention_mask": mask, "spatial_shapes": torch.tensor([ph, pw], dtype=torch.int64)}


@torch.inference_mode()
def extract_base_features(paths, bpool, bs_s1, bs_s2, workers, timings):
    import torchvision.transforms as T

    device = bpool.device
    n = len(paths)
    out = {
        k: torch.empty((n, d), dtype=torch.float32 if k in _FP32_FEATURES else torch.float16, device=device)
        for k, d in _BASE_DIMS.items()
    }
    out["img_stats"] = np.empty((n, 28), dtype=np.float32)
    str_paths = [str(p) for p in paths]
    csd_rc = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])

    def prep1(im, ow, oh, fb):
        return {
            "s224": np.asarray(im.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8),
            "cc": np.asarray(csd_rc(im), dtype=np.uint8),
            "cd": np.asarray(center_crop_pil(im, 224), dtype=np.uint8),
            "sw": letterbox_448(im),
            "stats": compute_img_stats(im, ow, oh, fb),
        }

    s1 = bpool.get_s1()
    amp_dtype = bpool.amp_dtype
    cpu_fields = ("stats", "spatial_shapes")
    if bpool.resident:
        s2 = _Stage2(bpool.get_s2(), amp_dtype)
        batch_size = max(bs_s1, bs_s2)

        def prep(path):
            im, ow, oh, fb = _rgb_512(path)
            return {**prep1(im, ow, oh, fb), **s2.prepare(im)}

        t0 = time.perf_counter()
        events = []
        try:
            for off, data in zip(range(0, n, batch_size), _prefetched(str_paths, batch_size, workers, prep, device, cpu_fields=cpu_fields)):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _s1_forward(s1, data, out, off, bs_s1, amp_dtype)
                end.record()
                events.append((start, end))
                s2.forward(data, out, off, bs_s2)
        finally:
            s2.close()
        torch.cuda.synchronize()
        s1_elapsed = sum(start.elapsed_time(end) for start, end in events) / 1000.0
        timings["stage1"] += s1_elapsed
        timings["stage2"] += time.perf_counter() - t0 - s1_elapsed
    else:
        t0 = time.perf_counter()
        for off, data in zip(range(0, n, bs_s1), _prefetched(str_paths, bs_s1, workers, lambda p: prep1(*_rgb_512(p)), device, cpu_fields=cpu_fields)):
            _s1_forward(s1, data, out, off, bs_s1, amp_dtype)
        torch.cuda.synchronize()
        timings["stage1"] += time.perf_counter() - t0
        del s1, data
        bpool.release_s1()

        s2 = _Stage2(bpool.get_s2(), amp_dtype)
        t0 = time.perf_counter()
        try:
            for off, data in zip(range(0, n, bs_s2), _prefetched(str_paths, bs_s2, workers, lambda p: s2.prepare(_rgb_512(p)[0]), device, cpu_fields=cpu_fields)):
                s2.forward(data, out, off, bs_s2)
        finally:
            s2.close()
        torch.cuda.synchronize()
        timings["stage2"] += time.perf_counter() - t0
        del s2, data
        bpool.release_s2()

    t0 = time.perf_counter()
    rc_scorer, h_aes, h_wm = bpool.rc
    X_rc = rc_scorer.feature_matrix(out["naflex1024"].cpu().numpy(), out["csd_crop"].cpu().numpy()).astype(np.float64)
    out["ricecake_scores"] = np.stack([
        (X_rc @ h_aes[0] + h_aes[1]).astype(np.float32),
        (X_rc @ h_wm[0] + h_wm[1]).astype(np.float32),
    ], axis=1)
    out["silva_scores"], out["silva_trunk512_silu"], out["silva_trunk_silu"] = bpool.silva.scores_and_trunks(out["so384"])
    timings["stage2"] += time.perf_counter() - t0
    return out


@torch.inference_mode()
def extract_pixai_features(
    paths: list[Path],
    bpool: BackbonePool,
    bs_pixai: int,
    workers: int,
    timings: dict[str, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    device = bpool.device
    pm, sub_w, sub_b, use_minus1, corner_v = bpool.get_pixai()
    t3 = time.perf_counter()
    n = len(paths)
    emb_out = torch.empty((n, 1024), dtype=torch.float16, device=device)
    tag_out = torch.empty((n, sub_w.shape[0]), dtype=torch.float16, device=device)

    def prep_pix(path: str) -> dict[str, np.ndarray]:
        with Image.open(path) as im:
            ImageOps.exif_transpose(im, in_place=True)
            if im.mode in ("P", "PA") or (im.mode in ("RGB", "L", "I") and "transparency" in im.info):
                im = im.convert("RGBA")
            elif im.mode in ("I;16", "I;16B", "I;16L"):
                a = (np.clip(np.asarray(im, dtype=np.int64), 0, 65535) >> 8).astype(np.uint8)
                im = Image.fromarray(a).convert("RGB")
            elif im.mode == "1":
                im = im.convert("L")
            w, h = im.size
            r = 1008.0 / float(max(1, w, h))
            nw, nh = max(1, int(w * r)), max(1, int(h * r))
            if nw != w or nh != h:
                im = im.resize((nw, nh), Image.Resampling.BILINEAR)
            if im.mode in ("RGBA", "LA"):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")
            canvas = Image.new("RGB", (1008, 1008), (corner_v, corner_v, corner_v))
            canvas.paste(im, ((1008 - nw) // 2, (1008 - nh) // 2))
        return {"pix": np.asarray(canvas, dtype=np.uint8)}

    for s0, data in zip(range(0, n, bs_pixai), _prefetched([str(p) for p in paths], bs_pixai, workers, prep_pix, device)):
        px = data["pix"].permute(0, 3, 1, 2).float().div_(255.0)
        if use_minus1:
            px.sub_(0.5).div_(0.5)
        amp_dtype = bpool.amp_dtype
        px = px.to(amp_dtype)
        with torch.autocast(device, amp_dtype):
            feat = pm.forward_feature(px)[-1]
            emb = pm.head_pool(feat.view(feat.shape[0], feat.shape[1], -1).permute(0, 2, 1))
            tlog = F.linear(emb, sub_w, sub_b)
        dst = slice(s0, s0 + len(px))
        emb_out[dst] = emb
        tag_out[dst] = tlog

    torch.cuda.synchronize()
    timings["pixai"] += time.perf_counter() - t3
    del pm, sub_w, sub_b, data, px, feat, emb, tlog
    bpool.release_pixai()
    return emb_out, tag_out


def route_to_pixai(
    scores_fast: np.ndarray,
    feats: dict[str, np.ndarray],
    cutoff: float,
    cascade: dict,
    band_below: float,
    band_above: float,
) -> tuple[np.ndarray, list[str]]:
    """Deterministic per-image routing using frozen trainpool proxy stats (zero batch dependence)."""
    lo = cutoff - band_below
    hi = cutoff + band_above
    in_band = (scores_fast >= lo) & (scores_fast <= hi)

    stats = feats["img_stats"]
    ext_ar = stats[:, 6] > math.log(float(cascade["ar_threshold"]))

    p_idx = cascade["probe_indices"]
    p_sub = feats["siglip_b224_text_probes"].cpu().numpy()[:, p_idx]
    pm = np.asarray(cascade["probe_mean"], dtype=np.float32)[None, :]
    ps = np.asarray(cascade["probe_std"], dtype=np.float32)[None, :]
    z = (p_sub - pm) / ps
    c_raw = np.max(z[:, [0, 1, 2]], axis=1) + 0.35 * z[:, 1] + 0.25 * z[:, 3] - 0.55 * z[:, 4] - 0.25 * z[:, 5]
    c_sc = (c_raw - float(cascade["comic_z_mean"])) / float(cascade["comic_z_std"])
    frac_mono = stats[:, 14]
    dense = (c_sc >= float(cascade["comic_score_thr"])) | (
        (c_sc >= float(cascade["comic_mono_score_thr"])) & (frac_mono >= float(cascade["comic_mono_frac_thr"]))
    )

    reasons = []
    esc = in_band | ext_ar | dense
    for i in range(len(scores_fast)):
        rs = []
        if in_band[i]:
            rs.append("band")
        if ext_ar[i]:
            rs.append("extreme_ar")
        if dense[i]:
            rs.append("dense_comic")
        reasons.append(";".join(rs))
    return esc, reasons


class BlockAccessor:
    """Build frozen feature blocks, keeping query blocks on CUDA and reference normalization on CPU."""

    def __init__(self, raw_dict, silva=None, device=None):
        self.raw = raw_dict
        self.silva = silva
        self.device = device
        self.cache = {}

    def _float(self, x):
        if self.device is not None:
            return torch.as_tensor(x, device=self.device).float()
        return np.asarray(x, dtype=np.float32)

    @staticmethod
    def _norm(x):
        if torch.is_tensor(x):
            return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return l2_norm_np(x)

    def l2(self, name):
        key = ("l2", name)
        if key not in self.cache:
            self.cache[key] = self._norm(self._float(self.raw[name]))
        return self.cache[key]

    def get(self, name, flip=False):
        key = (name, flip)
        if key not in self.cache:
            self.cache[key] = self._get(name, flip)
        return self.cache[key]

    def _get(self, name, flip):
        if name in FLIP_SET:
            return self.l2(f"{name}_flip" if flip else name)
        if name.endswith("_avg"):
            base = name[:-4]
            return self._norm(0.5 * (self.l2(base) + self.l2(f"{base}_flip")))
        if name in ("csd_detail", "swin448_s2", "so384_mid18", "so384_mid23", "naflex1024", "naflex1024_mid20", "pixai1008"):
            return self.l2(name)
        if name == "csd_delta":
            return self._norm(self.l2("csd_detail") - self.l2("csd_crop"))
        if name in ("silva_trunk512_silu", "silva_trunk_silu"):
            if name in self.raw:
                return self.raw[name]
            if "silva" not in self.cache:
                self.cache["silva"] = tuple(t.cpu().numpy() for t in self.silva.trunks(self.raw["so384"]))
            return self.cache["silva"][0 if name == "silva_trunk512_silu" else 1]
        if name in ("pixai_tag_prob_mkl", "pixai_tag_prob_nn"):
            t = self._float(self.raw["pixai_key_tags"])
            if torch.is_tensor(t):
                prob = (1.0 + (-t.clamp(-15.0, 15.0)).exp()).reciprocal()
                soft = (t / 4.0).tanh
            else:
                prob = 1.0 / (1.0 + np.exp(-np.clip(t, -15.0, 15.0)))
                soft = lambda: np.tanh(t / 4.0)
            return prob if name.endswith("_mkl") else 0.65 * prob + 0.35 * (0.5 * (soft() + 1.0))
        if name in ("img_stats", "text_probes"):
            return self._float(self.raw[name if name == "img_stats" else "siglip_b224_text_probes"])
        priors = ("ricecake_scores", "silva_scores")
        tab = ("img_stats", "siglip_b224_text_probes")
        blocks = {
            "pub_priors": ("danbooru_aes_logits", *priors),
            "nonswin_priors": priors,
            "meta_all_tab": (*tab, "danbooru_aes_logits", *priors),
            "meta_ns_tab": (*tab, *priors),
        }[name]
        vals = [self._float(self.raw[k]) for k in blocks]
        return torch.cat(vals, dim=1) if self.device is not None else np.concatenate(vals, axis=1)


def load_ref_trainpool(path: Path, need_pixai: bool, n_trainpool: int = 12284) -> BlockAccessor:
    """Memory-map the public trainpool band, touching PixAI tensors only when used."""
    keys = (
        "siglip_b224", "siglip_b224_flip", "siglip_b224_text_probes",
        "csd_crop", "csd_crop_flip", "csd_detail",
        "swin448", "swin448_flip", "swin448_s2",
        "danbooru_aes_logits", "img_stats",
        "so384", "so384_flip", "so384_mid18", "so384_mid23",
        "naflex1024", "naflex1024_mid20", "ricecake_scores", "silva_scores",
    )
    if need_pixai:
        keys += ("pixai1008", "pixai_key_tags")
    with safe_open(path, framework="np") as bank:
        raw = {}
        present = set(bank.keys())
        for key in keys:
            if key not in present:
                raise ValueError(f"Reference bank is missing {key}; rerun anime-aes-judge download --weights")
            shape = bank.get_slice(key).get_shape()
            if len(shape) != 2 or shape[0] != n_trainpool:
                raise ValueError(f"Reference bank {key} must have {n_trainpool} rows")
            raw[key] = bank.get_tensor(key)
    return BlockAccessor(raw)


def _pc_norm_gpu(t_fp32: torch.Tensor, mu_gpu: torch.Tensor, power_center: bool) -> torch.Tensor:
    t = t_fp32 - mu_gpu.unsqueeze(0)
    t = t / t.norm(dim=1, keepdim=True).clamp_min(1e-8)
    if power_center:
        t = torch.sign(t) * torch.sqrt(t.abs() + 1e-8)
        t = t / t.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return t


def _get_ref_gpu(ref: BlockAccessor, bname: str, device: str, ref_gpu: dict[str, torch.Tensor]) -> torch.Tensor:
    if bname not in ref_gpu:
        arr = ref.get(bname)
        dt = torch.float32 if arr.shape[1] <= 128 else torch.float16
        ref_gpu[bname] = torch.from_numpy(arr).to(device=device, dtype=dt)
    return ref_gpu[bname]


def _fold_positions(cache, group, folds, n_trainpool, device):
    key = (group, "positions")
    if key not in cache:
        positions = [torch.as_tensor(f["tr_idx"], dtype=torch.long, device="cpu") for f in folds]
        if any(x.ndim != 1 or x.numel() == 0 or int(x.min()) < 0 or int(x.max()) >= n_trainpool
               for x in positions):
            raise ValueError("Checkpoint reference indices are not remapped; rerun anime-aes-judge download --weights")
        cache[key] = [x.to(device) for x in positions]
    return cache[key]


def _fold_tensor(cache, key, value, device):
    if key not in cache:
        cache[key] = torch.as_tensor(value, device=device, dtype=torch.float32)
    return cache[key]


def _fold_readout(kernels, folds, cache, group, device, *, prob):
    logits = []
    for fold, (kernel, fd) in enumerate(zip(kernels, folds)):
        alpha = _fold_tensor(cache, (group, fold, "alpha"), fd["alpha"], device)
        bias = _fold_tensor(cache, (group, fold, "bias"), fd["bias"], device)
        logits.append(kernel @ alpha + bias[None, :])
    acc = np.zeros(tuple(logits[0].shape), dtype=np.float64)
    for lv in torch.stack(logits).cpu().numpy():
        acc += (sigmoid_np(lv) if prob else lv) / 5.0
    return safe_logit(acc) if prob else acc


@torch.no_grad()
def predict_member_group(
    ckpt_name: str,
    members: list[dict],
    ckpt_dir: Path,
    qry: BlockAccessor,
    ref: BlockAccessor | None,
    n_trainpool: int,
    n_q: int,
    device: str,
    ckpt_cache: dict[str, dict],
    ref_gpu: dict[str, torch.Tensor],
    timings: dict[str, float],
) -> dict[str, np.ndarray]:
    if ckpt_name not in ckpt_cache:
        tl = time.perf_counter()
        path = ckpt_dir / ckpt_name
        ckpt_cache[ckpt_name] = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        timings["head_load"] += time.perf_counter() - tl
    ck = ckpt_cache[ckpt_name]
    res: dict[str, np.ndarray] = {}
    fold_cache = ck.setdefault("_device_folds", {})

    if ckpt_name == "exp17_mkl6.pt":
        assert ref is not None
        gs = float(ck["gamma_scale"])
        tab_w = float(ck["tab_w"])
        for grp in ("all6", "ns6"):
            grp_ms = [m for m in members if ck["variants"][m["variant"]]["group"] == grp]
            if not grp_ms:
                continue
            specs = ck[f"specs_{grp}"]
            tab_name = ck[f"tab_{grp}"]
            fstats = ck[f"fold_stats_{grp}"]
            r_pos_list = _fold_positions(fold_cache, grp, fstats, n_trainpool, device)
            Ks = [torch.zeros((n_q, len(rp)), device=device, dtype=torch.float32) for rp in r_pos_list]
            wt = 0.0
            for bname, bw in specs:
                ak = "pixai_tag_prob_mkl" if bname == "pixai_tag_prob" else bname
                r_all = _get_ref_gpu(ref, ak, device, ref_gpu).float()
                q_all = qry.get(ak)
                for fold, (fs_d, rp) in enumerate(zip(fstats, r_pos_list)):
                    mu = _fold_tensor(fold_cache, (grp, fold, bname), fs_d["block_mu"][bname], device)
                    eq = _pc_norm_gpu(q_all, mu, True)
                    er = _pc_norm_gpu(r_all.index_select(0, rp), mu, True)
                    sq = (2.0 - 2.0 * (eq @ er.T).clamp(-1.0, 1.0)).clamp_min(0.0)
                    Ks[fold].add_(0.72 * torch.exp(-0.85 * gs * torch.sqrt(sq + 1e-6)) + 0.28 * torch.exp(-1.15 * gs * sq), alpha=bw)
                wt += bw
            rt_all = _get_ref_gpu(ref, tab_name, device, ref_gpu).float()
            qt_all = qry.get(tab_name)
            d_t = float(qt_all.shape[1])
            for fold, (fs_d, rp) in enumerate(zip(fstats, r_pos_list)):
                ts = fs_d["tab_stats"]
                mu_t = _fold_tensor(fold_cache, (grp, fold, "tab_mean"), ts["mean"], device)
                sd_t = _fold_tensor(fold_cache, (grp, fold, "tab_std"), ts["std"], device)
                tq = ((qt_all - mu_t) / sd_t).clamp(-6.0, 6.0)
                tr = ((rt_all.index_select(0, rp) - mu_t) / sd_t).clamp(-6.0, 6.0)
                sq_t = torch.cdist(tq, tr, p=2.0).square() / d_t
                Ks[fold].add_(0.5 * torch.exp(-0.65 * sq_t) + 0.5 * torch.exp(-0.65 * torch.sqrt(sq_t + 1e-6)), alpha=tab_w)
                Ks[fold].div_(wt + tab_w)
            for m in grp_ms:
                variant = m["variant"]
                res[m["id"]] = _fold_readout(Ks, ck["variants"][variant]["folds"], fold_cache, variant, device, prob=False)
        return res

    if ckpt_name == "exp16_multikernel_tuned.pt":
        assert ref is not None
        gs = float(ck["gamma_scale"])
        pc = bool(ck["power_center"])
        mode = ck["mode"]
        for inc_swin in (True, False):
            grp_ms = [m for m in members if bool(ck["variants"][m["variant"]]["include_swin"]) == inc_swin]
            if not grp_ms:
                continue
            ref_folds = ck["variants"][grp_ms[0]["variant"]]["folds"]
            specs = get_exp16_specs(include_swin=inc_swin, emphasis="balanced")
            tab_name = "meta_all_tab" if inc_swin else "meta_ns_tab"
            r_pos_list = _fold_positions(fold_cache, inc_swin, ref_folds, n_trainpool, device)
            Ks = [torch.zeros((n_q, len(rp)), device=device, dtype=torch.float32) for rp in r_pos_list]
            wt = 0.0
            for bname, bw in specs:
                r_all = _get_ref_gpu(ref, bname, device, ref_gpu).float()
                q_all = qry.get(bname)
                for fold, rp in enumerate(r_pos_list):
                    rr = r_all.index_select(0, rp)
                    mu = rr.mean(dim=0)
                    eq = _pc_norm_gpu(q_all, mu, pc)
                    er = _pc_norm_gpu(rr, mu, pc)
                    cos = (eq @ er.T).clamp(-1.0, 1.0)
                    sq = (2.0 - 2.0 * cos).clamp_min(0.0)
                    dist = torch.sqrt(sq + 1e-6)
                    if mode == "lap_heavy":
                        Ks[fold].add_(0.72 * torch.exp(-0.85 * gs * dist) + 0.28 * torch.exp(-1.15 * gs * sq), alpha=bw)
                    else:
                        Ks[fold].add_(0.50 * torch.exp(-0.95 * gs * dist) + 0.32 * torch.exp(-1.25 * gs * sq) + 0.18 * (0.5 * (cos + 1.0)).pow(2), alpha=bw)
                wt += bw
            rt_all = _get_ref_gpu(ref, tab_name, device, ref_gpu).float()
            qt_all = qry.get(tab_name)
            d_t = float(qt_all.shape[1])
            for fold, rp in enumerate(r_pos_list):
                rt = rt_all.index_select(0, rp)
                mu_t = rt.mean(dim=0)
                sd_t = rt.std(dim=0, unbiased=False).clamp_min(1e-5)
                tq = ((qt_all - mu_t) / sd_t).clamp(-6.0, 6.0)
                tr = ((rt - mu_t) / sd_t).clamp(-6.0, 6.0)
                sq_t = torch.cdist(tq, tr, p=2.0).square() / d_t
                Ks[fold].add_(0.5 * torch.exp(-0.65 * sq_t) + 0.5 * torch.exp(-0.65 * torch.sqrt(sq_t + 1e-6)), alpha=0.06)
                Ks[fold].div_(wt + 0.06)
            for m in grp_ms:
                variant = m["variant"]
                res[m["id"]] = _fold_readout(Ks, ck["variants"][variant]["folds"], fold_cache, variant, device, prob=True)
        return res

    if ckpt_name == "exp12_multikernel_all5.pt":
        assert ref is not None
        specs = [
            ("so384_avg", 0.20, 1.35, 0.90), ("so384_mid23", 0.08, 1.30, 0.85), ("so384_mid18", 0.06, 1.30, 0.85),
            ("naflex1024", 0.17, 1.35, 0.90), ("naflex1024_mid20", 0.06, 1.30, 0.85),
            ("csd_crop_avg", 0.09, 1.25, 0.85), ("csd_detail", 0.06, 1.25, 0.85), ("csd_delta", 0.02, 1.15, 0.80),
            ("siglip_b224_avg", 0.04, 1.25, 0.85), ("silva_trunk512_silu", 0.05, 1.20, 0.80),
            ("swin448_avg", 0.19, 1.35, 0.90), ("swin448_s2", 0.06, 1.30, 0.85),
        ]
        r_pos_list = _fold_positions(fold_cache, "all5", ck["folds"], n_trainpool, device)
        Ks = [torch.zeros((n_q, len(rp)), device=device, dtype=torch.float32) for rp in r_pos_list]
        wt = 0.0
        for bname, bw, gr, gl in specs:
            r_all = _get_ref_gpu(ref, bname, device, ref_gpu).float()
            q_all = qry.get(bname)
            for fold, rp in enumerate(r_pos_list):
                rr = r_all.index_select(0, rp)
                mu = rr.mean(dim=0)
                eq = _pc_norm_gpu(q_all, mu, False)
                er = _pc_norm_gpu(rr, mu, False)
                sq = (2.0 - 2.0 * (eq @ er.T).clamp(-1.0, 1.0)).clamp_min(0.0)
                Ks[fold].add_(0.45 * torch.exp(-gr * sq) + 0.55 * torch.exp(-gl * torch.sqrt(sq + 1e-6)), alpha=bw)
            wt += bw
        rt_all = _get_ref_gpu(ref, "meta_all_tab", device, ref_gpu).float()
        qt_all = qry.get("meta_all_tab")
        d_t = float(qt_all.shape[1])
        for fold, rp in enumerate(r_pos_list):
            rt = rt_all.index_select(0, rp)
            mu_t = rt.mean(dim=0)
            sd_t = rt.std(dim=0, unbiased=False).clamp_min(1e-5)
            tq = ((qt_all - mu_t) / sd_t).clamp(-6.0, 6.0)
            tr = ((rt - mu_t) / sd_t).clamp(-6.0, 6.0)
            sq_t = torch.cdist(tq, tr, p=2.0).square() / d_t
            Ks[fold].add_(torch.exp(-0.65 * sq_t), alpha=0.05)
            Ks[fold].div_(wt + 0.05)
        val = _fold_readout(Ks, ck["folds"], fold_cache, "all5", device, prob=True)
        for m in members:
            res[m["id"]] = val
        return res

    arch = ck["arch"]
    blocks = ck["blocks"]
    cfg = ck["cfg"]
    use_pc = bool(ck.get("use_pc", False))
    models_meta = ck["models"]
    fold_bmu: dict[int, dict] = {}
    fold_tstat: dict[int, dict] = {}
    for mm in models_meta:
        fl = int(mm["fold"])
        if mm.get("block_mu") is not None:
            fold_bmu[fl] = mm["block_mu"]
        if mm.get("tab_stats") is not None:
            fold_tstat[fl] = mm["tab_stats"]

    m_info = members[0]
    is_logit_avg = m_info["repr"] == "logit"
    acc = np.zeros((n_q, 4), dtype=np.float64)
    n_mod = len(models_meta)

    if "_net" not in ck:
        dims0 = models_meta[0]["dims"]
        with torch.device("meta"):
            if arch == "film_res":
                net = FiLMResOrdinalMLP(dims0, hidden=int(cfg.get("hidden", 640)), dropout=0.0, mod_drop=0.0)
            elif arch == "xattn":
                net = CrossModalityTransformerJudge(dims0, d_model=int(cfg.get("d_model", 256)), nhead=int(cfg.get("nhead", 4)), num_layers=int(cfg.get("num_layers", 2)), dropout=0.0, mod_drop=0.0)
            elif arch == "gated":
                net = GatedMultiBranchJudge(dims0, proj_dim=int(cfg.get("proj_dim", 256)), hidden=int(cfg.get("hidden", 512)), dropout=0.0, mod_drop=0.0, n_res=int(cfg.get("n_res", 1)))
            else:
                raise ValueError(f"Unsupported arch: {arch}")
        ck["_net"] = net.eval().to_empty(device=device)
    net = ck["_net"]
    target = net.state_dict()

    fold_inputs = {}
    fold_stats_gpu = ck.setdefault("_nn_fold_stats", {})
    pending = []
    for mm in models_meta:
        fl = int(mm["fold"])
        state = mm["state"]
        if state.keys() != target.keys():
            raise RuntimeError("Checkpoint state does not match the ensemble architecture")
        for k, v in state.items():
            if target[k].shape != v.shape:
                raise RuntimeError("Checkpoint parameter has the wrong shape")
            target[k].copy_(v, non_blocking=True)
        if fl not in fold_inputs:
            bmu = fold_bmu.get(fl, {})
            tstat = fold_tstat.get(fl, {})
            if fl not in fold_stats_gpu:
                fold_stats_gpu[fl] = {
                    "block": {b: t.to(device=device, dtype=torch.float32) for b, t in bmu.items()},
                    "tab": {
                        b: tuple(torch.as_tensor(tstat[b][stat], device=device, dtype=torch.float32) for stat in ("mean", "std"))
                        for b in tstat
                    },
                }
            stats = fold_stats_gpu[fl]
            both = []
            for b in blocks:
                if b in tstat:
                    raw = qry.get("pixai_tag_prob_nn" if b == "pixai_tag_prob" else b)
                    mu, sd = stats["tab"][b]
                    to = tf = ((raw - mu) / sd).clamp(-6.0, 6.0)
                else:
                    to = qry.get(b)
                    tf = qry.get(b, flip=True) if b in FLIP_SET else to
                    if use_pc and b in bmu:
                        mu = stats["block"][b]
                        to = _pc_norm_gpu(to, mu, True)
                        tf = _pc_norm_gpu(tf, mu, True) if b in FLIP_SET else to
                both.append(torch.cat((to, tf), dim=0))
            fold_inputs[fl] = both
        logits, _ = net(fold_inputs[fl])
        lo, lf = logits.split(n_q)
        if not is_logit_avg:
            lo, lf = lo.sigmoid(), lf.sigmoid()
        pending.append(0.5 * (lo + lf))
    for val in torch.stack(pending).cpu().numpy():
        acc += val / n_mod

    val = acc if is_logit_avg else safe_logit(acc, m_info.get("clip_p", 1e-5))
    for m in members:
        res[m["id"]] = val
    return res


def score_ensemble(
    mode_cfg: dict,
    ckpt_dir: Path,
    qry: BlockAccessor,
    ref: BlockAccessor | None,
    n_trainpool: int,
    n_q: int,
    device: str,
    ckpt_cache: dict[str, dict],
    ref_gpu: dict[str, torch.Tensor],
    timings: dict[str, float],
    reuse_preds: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    by_ckpt: dict[str, list[dict]] = {}
    all_preds: dict[str, np.ndarray] = {}
    for m in mode_cfg["members"]:
        if reuse_preds is not None and m["id"] in reuse_preds:
            all_preds[m["id"]] = reuse_preds[m["id"]]
        else:
            by_ckpt.setdefault(m["ckpt"], []).append(m)
    for ckpt_name, mlist in by_ckpt.items():
        all_preds.update(predict_member_group(ckpt_name, mlist, ckpt_dir, qry, ref, n_trainpool, n_q, device, ckpt_cache, ref_gpu, timings))

    fused_l = np.zeros((n_q, 4), dtype=np.float64)
    for m in mode_cfg["members"]:
        b = np.asarray(m["bias"], dtype=np.float64)[None, :]
        fused_l += float(m["weight"]) * (float(m["scale"]) * all_preds[m["id"]] + b)
    ag = float(mode_cfg["global_affine"]["scale"])
    bg = np.asarray(mode_cfg["global_affine"]["bias"], dtype=np.float64)[None, :]
    probs4 = np.minimum.accumulate(np.clip(sigmoid_np(ag * fused_l + bg), 0.0, 1.0), axis=1)
    scores, _ = raw_to_score_10(probs4, None, cal=mode_cfg["cal"])
    return scores, probs4, all_preds


def format_top_tags(pix_row_logits: np.ndarray, tag_names: list[str]) -> str:
    pr = sigmoid_np(pix_row_logits)
    top = np.argsort(pr)[-5:][::-1]
    return ";".join(f"{tag_names[j]}:{pr[j]:.2f}" for j in top if pr[j] >= 0.30)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image file, folder (recursive), .txt or .csv list")
    parser.add_argument("--out", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--mode", choices=("auto", "full", "fast"), default="auto", help="auto=2-stage cascade (default); full=100%% 6-backbone; fast=5-backbone only")
    parser.add_argument("--preset", choices=("strict", "balanced", "loose"), default="balanced")
    parser.add_argument("--cutoff", type=float, default=None, help="Optional numeric cutoff overriding --preset")
    parser.add_argument("--band-below", type=float, default=None, help="[auto] margin below cutoff routed to PixAI-1008 (default from bundle: 0.50)")
    parser.add_argument("--band-above", type=float, default=None, help="[auto] margin above cutoff routed to PixAI-1008 (default from bundle: 0.60)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--bundle", type=Path, default=ASSETS_DIR / "bundle.json")
    parser.add_argument("--pixai-meta", type=Path, default=ASSETS_DIR / "pixai_meta.json")
    parser.add_argument("--chunk-size", type=int, default=640, help="Max images per streaming chunk to cap RAM")
    parser.add_argument("--bs-s1", type=int, default=32)
    parser.add_argument("--bs-s2", type=int, default=16)
    parser.add_argument("--bs-pixai", type=int, default=8)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--low-vram", action="store_true", help="Unload each vision stage after processing a chunk (for <10 GB VRAM GPUs)")
    parser.add_argument("--copy-selected", type=Path, default=None, help="Optionally copy passing images (score >= cutoff) here")
    parser.add_argument("--hardlink", action="store_true", help="Use hardlinks instead of full copy with --copy-selected")
    args = parser.parse_args(argv)
    if min(args.chunk_size, args.bs_s1, args.bs_s2, args.bs_pixai, args.workers) < 1:
        parser.error("chunk size, batch sizes, and workers must be positive")

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    op_map = {o["key"]: float(o["cutoff"]) for o in bundle["operating_points"]}
    cutoff = float(args.cutoff) if args.cutoff is not None else op_map[args.preset]
    cascade = bundle.get("cascade", {})
    band_below = float(args.band_below) if args.band_below is not None else float(cascade.get("band_below", 0.50))
    band_above = float(args.band_above) if args.band_above is not None else float(cascade.get("band_above", 0.60))

    from .downloader import missing_backbones

    may_need_pixai = args.mode in ("auto", "full")
    ckpt_dir = args.weights_dir / "ckpts"
    ref_path = args.weights_dir / "ref_bank.safetensors"
    active_modes = ("fast", "full") if args.mode == "auto" else (args.mode,)
    checkpoints = {member["ckpt"] for mode in active_modes for member in bundle["modes"][mode]["members"]}
    required = [ref_path, *(ckpt_dir / name for name in sorted(checkpoints))]
    missing = [path for path in required if not path.is_file()]
    missing += missing_backbones(args.models_dir, need_pixai=may_need_pixai)
    if missing:
        parser.error("Missing required files:\n  " + "\n  ".join(map(str, missing)) +
                     "\nRun anime-aes-judge download --all with the same --models-dir and --weights-dir")
    pixai_meta = json.loads(args.pixai_meta.read_text(encoding="utf-8")) if may_need_pixai else None

    if not torch.cuda.is_available():
        parser.error("CUDA GPU is required for anime-aes-judge backbone extraction")
    device = "cuda"
    vram_total_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    resident = (not args.low_vram) and (vram_total_gb >= 10.0)
    if resident and sys.platform == "win32" and vram_total_gb <= 12.5:
        # Bound the caching allocator as well as live tensors. Leave room for
        # the desktop and allocations outside PyTorch (CUDA context/library state).
        usable = min(8.5, vram_total_gb - 2.75)
        torch.cuda.set_per_process_memory_fraction(usable / vram_total_gb)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    pix_names = pixai_meta["tag_names"] if pixai_meta is not None else []

    paths = collect_inputs(args.input)
    amp_dtype = _vision_dtype(device)
    dtype_label = "bf16" if amp_dtype is torch.bfloat16 else "fp16"
    band_info = f", band=[{cutoff-band_below:.2f},{cutoff+band_above:.2f}]+AR+comic" if args.mode == "auto" else ""
    print(f"[anime-aes-judge] mode={args.mode}{band_info}, cutoff={cutoff:.2f} ({args.preset}), dtype={dtype_label}, resident={resident} (VRAM={vram_total_gb:.1f}GB), inputs={len(paths)}", flush=True)
    if not paths:
        return 0

    t_start = time.perf_counter()
    t_ref0 = time.perf_counter()
    n_trainpool = int(bundle["n_trainpool"])
    ref_acc = load_ref_trainpool(ref_path, need_pixai=may_need_pixai, n_trainpool=n_trainpool)
    ref_load_s = time.perf_counter() - t_ref0

    bpool = BackbonePool(args.models_dir.resolve(), device=device, resident=resident, pixai_meta=pixai_meta, amp_dtype=amp_dtype)
    ref_acc.silva = bpool.silva
    ckpt_cache: dict[str, dict] = {}
    ref_gpu: dict[str, torch.Tensor] = {}
    timings = {"stage1": 0.0, "stage2": 0.0, "pixai": 0.0, "heads": 0.0, "head_load": 0.0}
    fast_cfg = bundle["modes"]["fast"]
    full_cfg = bundle["modes"]["full"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.copy_selected is not None:
        args.copy_selected.mkdir(parents=True, exist_ok=True)

    fields = ["path", "score", "keep", "tier", "stage", "route_reason", "score_fast5", "p_ge4", "p_ge6", "p_ge7", "p_ge8", "top_pixai_tags"]
    kept_total = 0
    esc_total = 0

    try:
        with args.out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for c0 in range(0, len(paths), args.chunk_size):
                c_paths = paths[c0:c0 + args.chunk_size]
                nc = len(c_paths)
                feats = extract_base_features(c_paths, bpool, args.bs_s1, args.bs_s2, args.workers, timings)
                tags_str = [""] * nc
                reasons = [""] * nc
                stages = ["fast5"] * nc

                if args.mode == "fast":
                    th = time.perf_counter()
                    hl0 = timings["head_load"]
                    qry = BlockAccessor(feats, device=device)
                    scores, probs4, _ = score_ensemble(fast_cfg, ckpt_dir, qry, ref_acc, n_trainpool, nc, device, ckpt_cache, ref_gpu, timings)
                    del qry
                    scores_fast = scores
                    timings["heads"] += (time.perf_counter() - th) - (timings["head_load"] - hl0)
                elif args.mode == "full":
                    p_emb, p_tag = extract_pixai_features(c_paths, bpool, args.bs_pixai, args.workers, timings)
                    feats["pixai1008"] = p_emb
                    feats["pixai_key_tags"] = p_tag
                    th = time.perf_counter()
                    hl0 = timings["head_load"]
                    qry = BlockAccessor(feats, device=device)
                    scores, probs4, _ = score_ensemble(full_cfg, ckpt_dir, qry, ref_acc, n_trainpool, nc, device, ckpt_cache, ref_gpu, timings)
                    del qry
                    scores_fast = np.full(nc, np.nan)
                    stages = ["full6"] * nc
                    reasons = ["full"] * nc
                    for i, row in enumerate(p_tag.cpu().numpy()):
                        tags_str[i] = format_top_tags(row, pix_names)
                    del p_emb, p_tag
                    esc_total += nc
                    timings["heads"] += (time.perf_counter() - th) - (timings["head_load"] - hl0)
                else:  # auto: 2-stage cascade
                    th = time.perf_counter()
                    hl0 = timings["head_load"]
                    qry_fast = BlockAccessor(feats, device=device)
                    scores_fast, probs4, fast_preds = score_ensemble(fast_cfg, ckpt_dir, qry_fast, ref_acc, n_trainpool, nc, device, ckpt_cache, ref_gpu, timings)
                    del qry_fast
                    scores = scores_fast.copy()
                    esc_mask, reasons = route_to_pixai(scores_fast, feats, cutoff, cascade, band_below, band_above)
                    esc_idx = np.flatnonzero(esc_mask)
                    timings["heads"] += (time.perf_counter() - th) - (timings["head_load"] - hl0)

                    if len(esc_idx) > 0:
                        esc_paths = [c_paths[int(i)] for i in esc_idx]
                        p_emb, p_tag = extract_pixai_features(esc_paths, bpool, args.bs_pixai, args.workers, timings)
                        th2 = time.perf_counter()
                        hl1 = timings["head_load"]
                        gpu_idx = torch.as_tensor(esc_idx, device=device)
                        sub_feats = {k: v.index_select(0, gpu_idx) if torch.is_tensor(v) else v[esc_idx] for k, v in feats.items()}
                        sub_feats["pixai1008"] = p_emb
                        sub_feats["pixai_key_tags"] = p_tag
                        qry_sub = BlockAccessor(sub_feats, device=device)
                        reuse = {k: v[esc_idx] for k, v in fast_preds.items()}
                        sc_full, p4_full, _ = score_ensemble(full_cfg, ckpt_dir, qry_sub, ref_acc, n_trainpool, len(esc_idx), device, ckpt_cache, ref_gpu, timings, reuse_preds=reuse)
                        tag_rows = p_tag.cpu().numpy()
                        for j, gi in enumerate(esc_idx):
                            gi_i = int(gi)
                            scores[gi_i] = sc_full[j]
                            probs4[gi_i] = p4_full[j]
                            stages[gi_i] = "full6"
                            tags_str[gi_i] = format_top_tags(tag_rows[j], pix_names)
                        esc_total += len(esc_idx)
                        timings["heads"] += (time.perf_counter() - th2) - (timings["head_load"] - hl1)
                        del sub_feats, qry_sub, p_emb, p_tag

                for i, p in enumerate(c_paths):
                    sc = float(scores[i])
                    keep = int(sc >= cutoff)
                    kept_total += keep
                    sf_s = "" if np.isnan(scores_fast[i]) else f"{float(scores_fast[i]):.4f}"
                    writer.writerow({
                        "path": str(p), "score": f"{sc:.4f}", "keep": keep,
                        "tier": TIER_LABELS[int(np.searchsorted(TIER5_CUTS, sc, side="right"))],
                        "stage": stages[i], "route_reason": reasons[i], "score_fast5": sf_s,
                        "p_ge4": f"{probs4[i, 0]:.4f}", "p_ge6": f"{probs4[i, 1]:.4f}",
                        "p_ge7": f"{probs4[i, 2]:.4f}", "p_ge8": f"{probs4[i, 3]:.4f}",
                        "top_pixai_tags": tags_str[i],
                    })
                    if keep and args.copy_selected is not None:
                        dst = args.copy_selected / f"{sc:.2f}_{p.name}"
                        if not dst.exists():
                            if args.hardlink:
                                os.link(p, dst)
                            else:
                                shutil.copy2(p, dst)

                del feats
                if resident:
                    # Every normalized block used by a head is now cached on GPU.
                    ref_acc.cache.clear()
                else:
                    ref_gpu.clear()
                    torch.cuda.empty_cache()
                done = c0 + nc
                infer_s = timings["stage1"] + timings["stage2"] + timings["pixai"] + timings["heads"]
                print(
                    f"  [anime-aes-judge] {done}/{len(paths)} | kept={kept_total} ({100*kept_total/done:.1f}%) "
                    f"| pixai={esc_total}/{done} ({100*esc_total/done:.1f}%) "
                    f"| infer={done/max(infer_s,1e-3):.2f} img/s | RAM={ram_gb():.2f}GB",
                    flush=True,
                )
    finally:
        ref_gpu.clear()
        bpool.close()

    total_s = time.perf_counter() - t_start
    infer_s = timings["stage1"] + timings["stage2"] + timings["pixai"] + timings["heads"]
    peak_vram = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    print(
        f"[anime-aes-judge] DONE ({kept_total}/{len(paths)} passed >= {cutoff:.2f}, "
        f"PixAI escalated {esc_total}/{len(paths)} = {100*esc_total/len(paths):.1f}%)\n"
        f"  Timing: total={total_s:.1f}s (backbone_load={bpool.load_seconds:.1f}s, head_load={timings['head_load']:.1f}s, ref_load={ref_load_s:.1f}s) | "
        f"pure_infer={infer_s:.1f}s ({len(paths)/max(infer_s,1e-3):.2f} img/s: "
        f"s1={timings['stage1']:.1f}s, s2={timings['stage2']:.1f}s, pixai={timings['pixai']:.1f}s, heads={timings['heads']:.1f}s) | "
        f"peak_VRAM={peak_vram:.2f}GB, RAM={ram_gb():.2f}GB",
        flush=True,
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
