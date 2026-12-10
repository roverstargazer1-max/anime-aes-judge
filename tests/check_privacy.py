"""Scan the public checkout and, optionally, unpacked release weights."""

import argparse
from collections import Counter
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 5_000_000
# Keep the match rules from matching the literal spelling of their own source.
FORBIDDEN = (
    "dia" + "mo", "st" + "ar" + "si" + "ft", "live_" + "test_500",
    "catalog." + "csv", "splits." + "csv", "H" + "盘", "H:" + "\\",
    "F:" + "\\AI", "C:" + "\\Users", "D:" + "\\AI-Tools",
    "Koo" + "U", "Lu" + "na", "明日" + "方舟", "世界" + "计划",
    "兰" + "斯", "刻" + "CG", "公主" + "殿下", "碧蓝" + "档案", "Rel" + "la",
)
CONTENT_RULES = (
    ("Windows drive path", re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:(?:\\|/(?!/))")),
    ("email address", re.compile(r"\b[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}\b")),
    ("token-like value", re.compile(
        r"\b(?:gh[pousr]_[A-Za-z0-9]{24,}|github_" r"pat_[A-Za-z0-9_]{20,}|"
        r"h[f]_[A-Za-z0-9]{20,}|s[k]-[A-Za-z0-9_-]{20,}|A[K]IA[A-Z0-9]{16})\b"
    )),
)
BANNED_EXTENSIONS = set("""
    .png .jpeg .jpg .jfif .webp .gif .avif .bmp .tif .tiff .heic .ico .svg .psd
    .sqlite .sqlite3 .db .csv .tsv .parquet .arrow .jsonl .pt .pth .pkl .pickle
    .ckpt .bin .safetensors .npy .npz .tar .zip .gz .7z .rar .whl .pdf .exe .dll
    .so .dylib .pyc .mp4 .mov .webm
""".split())

REFERENCE = {
    "siglip_b224": (768, "F16"), "siglip_b224_flip": (768, "F16"),
    "siglip_b224_text_probes": (32, "F32"),
    "csd_crop": (768, "F16"), "csd_crop_flip": (768, "F16"), "csd_detail": (768, "F16"),
    "swin448": (1024, "F16"), "swin448_flip": (1024, "F16"), "swin448_s2": (512, "F16"),
    "danbooru_aes_logits": (4, "F32"), "img_stats": (28, "F32"),
    "so384": (1152, "F16"), "so384_flip": (1152, "F16"),
    "so384_mid18": (1152, "F16"), "so384_mid23": (1152, "F16"),
    "naflex1024": (1152, "F16"), "naflex1024_mid20": (1152, "F16"),
    "ricecake_scores": (2, "F32"), "silva_scores": (4, "F32"),
    "pixai1008": (1024, "F16"), "pixai_key_tags": (384, "F16"),
}
N_REF = 12284
CHECKPOINT_REJECT = {
    "sha256", "hash", "path", "paths", "orig_path", "orig_paths", "val_idx",
    "test_idx", "row_idx", "oof", "dataset", "dataset_name", "filename", "filenames",
    "source", "author", "username", "email", "trainpool_sha_prefix", "samples",
}
KERNEL_FOLDS = {
    "exp12_multikernel_all5.pt": 5,
    "exp16_multikernel_tuned.pt": 15,
    "exp17_mkl6.pt": 10,
}
NEURAL_ROOT = {"arch", "blocks", "cfg", "models", "use_pc"}
KERNEL_ROOT = {"folds", "gamma_scale", "power_center", "mode", "tab_w", "specs_all6",
               "specs_ns6", "tab_all6", "tab_ns6", "fold_stats_all6", "fold_stats_ns6",
               "variants"}


def sensitive(value):
    folded = value.casefold()
    return (any(item.casefold() in folded for item in FORBIDDEN) or
            any(pattern.search(value) for _, pattern in CONTENT_RULES))


def repo_audit(root):
    files = violations = 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if ".git" in rel.parts:
            continue
        if path.is_symlink():
            print("Violation: symbolic link in checkout")
            violations += 1
            continue
        if not path.is_file():
            continue
        files += 1
        if sensitive(rel.as_posix()):
            print(f"Violation: file #{files} has a restricted name")
            violations += 1
        if (path.suffix.lower() in BANNED_EXTENSIONS or path.name == "data.js" or
                {"images", "thumbs"}.intersection(rel.parts)):
            print(f"Violation: file #{files} has a restricted type")
            violations += 1
        if path.stat().st_size >= LIMIT:
            print(f"Violation: file #{files} meets or exceeds {LIMIT} bytes")
            violations += 1
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except (UnicodeError, OSError):
            print(f"Violation: file #{files} is not readable UTF-8")
            violations += 1
            continue
        if "\0" in content or sensitive(content):
            print(f"Violation: file #{files} contains restricted content")
            violations += 1
    return files, violations


def weights_audit(root):
    import math
    import torch
    from safetensors import safe_open

    totals = Counter()
    paths = sorted(root.rglob("*.pt"))
    full = {"exp08_gated_nonswin_expert.pt", "exp10_gated_all5_focal_margin.pt",
            "exp17_mkl6.pt", "exp18_filmres6_cl.pt", "exp19_xattn6_clean.pt"}
    extra = {"exp07_gated_all5_v1.pt", "exp09_gated_all5_debias_bt.pt",
             "exp11_xattn_transformer_all5.pt", "exp12_multikernel_all5.pt",
             "exp14_cl_denoised_filmres.pt", "exp16_multikernel_tuned.pt"}
    names = {p.name for p in paths}
    if names not in (full, full | extra) or len(paths) != len(names):
        print("Violation: unexpected or incomplete checkpoint set")
        totals["violations"] += 1

    def audit_checkpoint(data, expected_folds):
        folds = []

        def walk(value, context=None):
            if torch.is_tensor(value):
                totals["checkpoint_tensors"] += 1
                if context == "tr_idx":
                    if (value.dtype != torch.int32 or value.ndim != 1 or
                            value.numel() == 0 or len(value.unique()) != len(value) or
                            value.min().item() < 0 or value.max().item() >= N_REF):
                        return False
                    folds.append(value)
                    if len(value) not in {9802, 9833, 9834}:
                        return False
                elif value.dtype not in (torch.float16, torch.float32):
                    return False
                return True
            if context == "tr_idx":
                return False
            if isinstance(value, dict):
                valid = True
                for key, item in value.items():
                    totals["metadata_keys"] += 1
                    if (not isinstance(key, str) or sensitive(key) or
                            not re.fullmatch(r"[A-Za-z0-9_.]+", key) or key.casefold() in CHECKPOINT_REJECT):
                        valid = False
                    if not walk(item, key):
                        valid = False
                return valid
            if isinstance(value, (tuple, list)):
                valid = [walk(item) for item in value]
                return all(valid)
            totals["metadata_values"] += 1
            if isinstance(value, str):
                return (bool(re.fullmatch(r"[A-Za-z0-9_.]+", value)) and not sensitive(value)
                        and not re.fullmatch(r"[A-Fa-f0-9]{32,}", value)
                        and Path(value).suffix.lower() not in BANNED_EXTENSIONS)
            if isinstance(value, bool) or value is None:
                return True
            if isinstance(value, int):
                return 0 <= value <= 8192
            return isinstance(value, float) and math.isfinite(value)

        if not isinstance(data, dict):
            return False
        valid = walk(data)
        if expected_folds:
            root_ok = data.keys() <= KERNEL_ROOT
        else:
            root_ok = {"arch", "blocks", "cfg", "models"} <= data.keys() <= NEURAL_ROOT
        totals["folds"] += len(folds)
        return (valid and root_ok and len(folds) == expected_folds and
                (not folds or torch.equal(torch.cat(folds).unique(), torch.arange(N_REF, dtype=torch.int32))))

    for i, path in enumerate(paths, start=1):
        try:
            if path.is_symlink() or path.relative_to(root).parts != ("ckpts", path.name):
                raise ValueError("Unexpected checkpoint path")
            data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if not audit_checkpoint(data, KERNEL_FOLDS.get(path.name, 0)):
                raise ValueError("Restricted metadata or invalid fold")
            del data
        except Exception:
            print(f"Violation: checkpoint #{i} failed its metadata/schema audit")
            totals["violations"] += 1

    try:
        ref = root / "ref_bank.safetensors"
        if ref.is_symlink():
            raise ValueError("Unexpected reference path")
        with safe_open(ref, framework="np") as bank:
            if set(bank.keys()) != REFERENCE.keys() or bank.metadata() is not None:
                raise ValueError("Unexpected tensor names or metadata")
            for key, (width, dtype) in REFERENCE.items():
                info = bank.get_slice(key)
                if info.get_shape() != [N_REF, width] or info.get_dtype() != dtype:
                    raise ValueError("Unexpected tensor dimensions or dtype")
                totals["ref_tensors"] += 1
    except Exception:
        print("Violation: reference bank failed its tensor/schema audit")
        totals["violations"] += 1
    print(f"Weight audit: checkpoints={len(paths)}, checkpoint tensors={totals['checkpoint_tensors']}, "
          f"metadata keys={totals['metadata_keys']}, metadata values={totals['metadata_values']}, "
          f"remapped fold vectors={totals['folds']}, reference tensors={totals['ref_tensors']}, "
          f"reference rows={N_REF if totals['ref_tensors'] == len(REFERENCE) else 0}")
    return totals["violations"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-weights-dir", type=Path)
    args = parser.parse_args(argv)
    files, violations = repo_audit(ROOT)
    if args.audit_weights_dir is not None:
        violations += weights_audit(args.audit_weights_dir)
    print(f"Privacy check: files={files}, violations={violations}")
    return int(violations != 0)


if __name__ == "__main__":
    sys.exit(main())
