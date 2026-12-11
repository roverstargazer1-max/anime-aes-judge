"""Offline CPU smoke tests using generated data rather than model downloads or real images."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from anime_aes_judge import downloader, evaluate, gallery
from anime_aes_judge.architectures import (
    CrossModalityTransformerJudge,
    FiLMResOrdinalMLP,
    GatedMultiBranchJudge,
    raw_to_score_10,
)
from anime_aes_judge.image_ops import center_crop_pil, compute_img_stats, letterbox_448, open_rgb_512


ROOT = Path(__file__).resolve().parents[1]


def _csv(path: Path, columns: list[str], rows: list[list]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return path


def _invoke(main, args) -> tuple[int, str]:
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        result = main([str(arg) for arg in args])
    return result, output.getvalue()


def _tar(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as archive:
        for name, payload in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


class _Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.scripts = []

    def handle_starttag(self, tag, attrs):
        if tag == "script" and not dict(attrs).get("src"):
            self.active = True
            self.scripts.append("")

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.scripts[-1] += data


class TempCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="anime-aes-judge-smoke-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class ArchitectureTests(unittest.TestCase):
    def test_forward_cpu(self):
        dims = [8, 9, 10, 5]
        blocks = [torch.rand(3, size, device="cpu") for size in dims]
        factories = (
            lambda: FiLMResOrdinalMLP(dims, hidden=16),
            lambda: CrossModalityTransformerJudge(dims, d_model=16, nhead=4, num_layers=1),
            lambda: GatedMultiBranchJudge(dims, proj_dim=8, hidden=16),
        )
        for factory in factories:
            model = factory().eval()
            with self.subTest(model=model.__class__.__name__), torch.inference_mode():
                logits, rank = model(blocks)
                self.assertEqual(tuple(logits.shape), (3, 4))
                self.assertEqual(tuple(rank.shape), (3,))
                self.assertTrue(torch.isfinite(logits).all())
                self.assertTrue(torch.isfinite(rank).all())

    def test_score_monotonicity(self):
        probabilities = np.tile(np.linspace(0.01, 0.99, 101)[:, None], (1, 4))
        rank = np.linspace(-4, 4, len(probabilities))
        calibration = {"cuts_z": [-2.0, -0.5, 0.5, 2.0], "scale_lo": 1.0, "scale_hi": 1.0}
        for case in (None, calibration):
            score, signal = raw_to_score_10(probabilities, rank, case)
            self.assertTrue((np.diff(score) > 0).all())
            self.assertTrue((np.diff(signal) > 0).all())
            self.assertTrue(((score >= 1) & (score <= 10)).all())

    def test_vision_dtype_selection(self):
        from anime_aes_judge import scorer
        with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(scorer._vision_dtype("cuda"), torch.bfloat16)
        with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)), patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertEqual(scorer._vision_dtype("cuda"), torch.float16)
        with patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)), patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(scorer._vision_dtype("cuda"), torch.float16)


class ImageOpsTests(TempCase):
    def test_rgb_alpha_palette_and_size(self):
        rgba = self.root / "alpha.png"
        image = Image.new("RGBA", (32, 16), (255, 0, 0, 0))
        image.putpixel((1, 0), (255, 0, 0, 255))
        image.save(rgba)
        rgb, width, height, nbytes = open_rgb_512(str(rgba))
        self.assertEqual((rgb.mode, width, height), ("RGB", 32, 16))
        self.assertEqual(nbytes, rgba.stat().st_size)
        self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(rgb.getpixel((1, 0)), (255, 0, 0))

        indexed = self.root / "indexed.png"
        palette = Image.new("P", (4, 4), 0)
        palette.putpalette([100, 100, 100, 0, 255, 0] + [0] * 762)
        palette.putpixel((1, 0), 1)
        palette.save(indexed, transparency=0)
        rgb, *_ = open_rgb_512(str(indexed))
        self.assertEqual(rgb.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(rgb.getpixel((1, 0)), (0, 255, 0))

        large = self.root / "large.png"
        Image.new("RGB", (600, 900), "navy").save(large)
        rgb, width, height, _ = open_rgb_512(str(large))
        self.assertEqual((width, height), (600, 900))
        self.assertEqual(rgb.size, (512, 768))

    def test_stats_letterbox_crop(self):
        im = Image.new("RGB", (64, 32), "navy")
        stats = np.asarray(compute_img_stats(im, 64, 32, 1024))
        self.assertEqual(stats.shape, (28,))
        self.assertTrue(np.isfinite(stats).all())
        canvas = letterbox_448(im)
        self.assertEqual(canvas.shape, (448, 448, 3))
        self.assertEqual(canvas.dtype, np.uint8)
        self.assertEqual(tuple(canvas[0, 0]), (255, 255, 255))
        self.assertEqual(tuple(canvas[224, 224]), (0, 0, 128))
        self.assertEqual(center_crop_pil(im, 48).size, (48, 48))
        self.assertEqual(center_crop_pil(im, 16).getpixel((0, 0)), (0, 0, 128))


class GalleryTests(TempCase):
    def test_render_gallery_and_parse_data(self):
        rows, manifest = [], []
        for i in range(4):
            img = self.root / f"synthetic-{i}.png"
            Image.new("RGB", (32 + i, 16), (i * 30, 50, 160)).save(img)
            rows.append([img, 6 + i / 2, 1, "6", "full6" if i % 2 else "fast5", "uncertain", 6.1,
                         0.9, 0.8, 0.4, 0.1, ""])
            manifest.append([img.name, "fixture", "sample", str(img), 32 + i, 16, 1])
        scores = _csv(self.root / "scores.csv",
                      ["path", "score", "keep", "tier", "stage", "route_reason", "score_fast5", "p_ge4", "p_ge6", "p_ge7", "p_ge8", "top_pixai_tags"], rows)
        metadata = _csv(self.root / "manifest.csv", ["staged_name", "source", "top_subdir", "orig_path", "width", "height", "size_kb"], manifest)
        output = self.root / "gallery"
        self.assertEqual(_invoke(gallery.main, ["--scores", scores, "--manifest", metadata, "--out-dir", output,
                                               "--title", "Synthetic review", "--workers", 2])[0], 0)
        markup = (output / "index.html").read_text(encoding="utf-8")
        js = (output / "data.js").read_text(encoding="utf-8")
        self.assertIn("Synthetic review", markup + js)
        self.assertTrue(js.startswith("window.LIVE_DATA="))
        self.assertTrue(js.rstrip().endswith(";"))
        data = json.loads(js.strip().removeprefix("window.LIVE_DATA=").removesuffix(";"))
        self.assertEqual(len(data["rows"]), 4)
        self.assertEqual({row["src"] for row in data["rows"]}, {"fixture"})
        self.assertEqual(len(list((output / "thumbs").glob("*.jpg"))), 4)

        node = shutil.which("node")
        if node:
            scripts = _Scripts()
            scripts.feed(markup)
            self.assertTrue(scripts.scripts)
            for script in (js, *scripts.scripts):
                result = subprocess.run([node, "--check"], input=script, capture_output=True,
                                        encoding="utf-8", timeout=20, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)


class EvaluateTests(TempCase):
    def test_feedback(self):
        cols = ["score", "feedback", "tier", "source", "top_subdir", "stage", "route_reason", "orig_path"]
        rows = [[7.2, "ok", "7", "fixture", "sample", "full6", "near", "/opaque/private-1.png"],
                [7.7, "hi", "7", "fixture", "sample", "fast5", "far", "/opaque/private-2.png"],
                [6.4, "lo", "6", "fixture", "sample", "full6", "near", "/opaque/private-3.png"],
                [6.1, "", "6", "fixture", "sample", "fast5", "far", "/opaque/private-4.png"]]
        feedback = _csv(self.root / "feedback.csv", cols, rows)
        target = self.root / "report.json"
        code, console = _invoke(evaluate.main, ["feedback", "--csv", feedback, "--by-subdir", "--json-out", target])
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(code, 0, console)
        self.assertEqual(report["summary"]["labeled"], 3)
        for field in ("agree", "high", "low"):
            self.assertEqual(report["summary"][field]["hits"], 1)
        self.assertEqual(report["summary"]["pass_satisfaction"]["rate"], 0.5)
        self.assertEqual(report["summary"]["reject_reasonableness"]["rate"], 0.0)
        self.assertEqual(len(report["threshold_sweep"]), 11)
        self.assertEqual(set(report["breakdown"]), {"tier", "source", "top_subdir", "stage", "route_reason"})
        self.assertNotIn("private-", console + target.read_text(encoding="utf-8"))

    def test_labels_with_name_join_and_custom_columns(self):
        ratings = [2, 5, 6, 7, 8]
        scores = _csv(self.root / "scores.csv", ["image", "pred"],
                      [[f"/synthetic/photo-{i}.png", rating] for i, rating in enumerate(ratings)])
        labels = _csv(self.root / "labels.csv", ["image", "human"],
                      [[f"/other/PHOTO-{i}.PNG", rating] for i, rating in enumerate(ratings)])
        target = self.root / "report.json"
        code, console = _invoke(evaluate.main, ["labels", "--scores", scores, "--labels", labels,
                                               "--match-by", "name", "--path-col", "image", "--score-col", "pred",
                                               "--label-col", "human", "--json-out", target])
        self.assertEqual(code, 0, console)
        report = json.loads(target.read_text(encoding="utf-8"))
        for key in ("auc_at_7", "pr_auc_at_7", "qwk5", "pearson", "spearman"):
            self.assertAlmostEqual(report[key], 1.0)
        self.assertEqual(report["n"], 5)
        self.assertEqual(report["mae"], 0)
        self.assertEqual(report["rmse"], 0)
        self.assertEqual(report["confusion_matrix"], np.eye(5, dtype=int).tolist())
        self.assertEqual(report["operating_point"]["f1_at_7"], 1.0)
        self.assertNotIn("photo-", console + target.read_text(encoding="utf-8"))

    def test_parity_pass_numeric_failure_and_nan(self):
        cols = ["path", "score", "stage", "route_reason"]
        base = _csv(self.root / "base.csv", cols, [["/samples/a.png", 6.5, "fast5", "far"],
                                                  ["/samples/b.png", 7.5, "full6", "near"]])
        candidate = self.root / "candidate.csv"
        target = self.root / "report.json"
        args = ["parity", "--baseline", base, "--candidate", candidate, "--json-out", target]
        _csv(candidate, cols, [["/samples/./a.png", 6.501, "fast5", "far"],
                               ["/samples/b.png", 7.499, "full6", "near"]])
        code, console = _invoke(evaluate.main, args)
        self.assertEqual(code, 0, console)
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertTrue(report["schema"]["passed"])
        self.assertEqual(report["matched"], 2)
        self.assertEqual(report["score_delta"]["fast5"]["n"], 1)
        self.assertAlmostEqual(report["score_delta"]["full6"]["max_abs"], 0.001)
        self.assertEqual(report["route_flips"], 0)
        self.assertNotIn("/samples/", console + target.read_text(encoding="utf-8"))
        _csv(candidate, cols, [["/samples/a.png", 6.1, "full6", "near"],
                               ["/samples/b.png", "NaN", "full6", "near"]])
        code, console = _invoke(evaluate.main, args)
        self.assertEqual(code, 1, console)
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(report["quality"]["candidate"]["nan_or_inf"], 1)
        self.assertEqual(report["route_flips"], 1)
        self.assertEqual(report["threshold_flips"]["6.30"], 1)
        self.assertFalse(report["tolerances_passed"])

        _csv(candidate, cols[:-1], [["/samples/a.png", 6.5, "fast5"]])
        code, console = _invoke(evaluate.main, args)
        self.assertEqual(code, 1, console)
        report = json.loads(target.read_text(encoding="utf-8"))
        self.assertFalse(report["schema"]["passed"])
        self.assertEqual(report["schema"]["candidate_missing_required"], 1)


class DownloaderTests(TempCase):
    def test_check_reports_missing_assets(self):
        code, console = _invoke(downloader.main, ["--check", "--models-dir", self.root / "models",
                                                  "--weights-dir", self.root / "weights"])
        self.assertNotEqual(code, 0)
        self.assertIn("missing", console.lower())
        self.assertIn("ref_bank.safetensors", console)

    def test_reject_tar_traversal_before_writing(self):
        archive = self.root / "unsafe.tar"
        target = self.root / "target"
        _tar(archive, {"ckpts/good.pt": b"synthetic", "../escaped.pt": b"unexpected"})
        with self.assertRaises(ValueError):
            downloader.safe_extract_tar(archive, target)
        self.assertFalse((self.root / "escaped.pt").exists())
        self.assertFalse((target / "ckpts" / "good.pt").exists())

    def test_local_manifest_verified_before_install(self):
        release, assets, target = (self.root / name for name in ("release", "assets", "weights"))
        release.mkdir()
        assets.mkdir()
        for name, checkpoints in downloader.WEIGHT_FILES.items():
            _tar(release / name, dict.fromkeys(checkpoints, b"synthetic"))
        (release / downloader.REF_ASSET).write_bytes(b"synthetic")
        checksums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(release.iterdir())]
        manifest = assets / "SHA256SUMS.txt"
        manifest.write_text("\n".join(checksums) + "\n", encoding="ascii")
        with patch.object(downloader, "ASSETS_DIR", assets):
            args = ["--weights", "--from-local-dir", release, "--weights-dir", target]
            code, console = _invoke(downloader.main, args)
            self.assertEqual(code, 0, console)
            self.assertEqual(len(list((target / "ckpts").glob("*.pt"))), 11)
            self.assertEqual((target / "ref_bank.safetensors").read_bytes(), b"synthetic")
            (release / downloader.REF_ASSET).write_bytes(b"corrupted")
            rejected = self.root / "rejected"
            code, console = _invoke(downloader.main, [*args[:-1], rejected])
            self.assertNotEqual(code, 0)
            self.assertRegex(console.lower(), r"sha.?256|checksum|digest")
            self.assertFalse((rejected / "ref_bank.safetensors").exists())

    def test_hf_weight_download_defaults_and_cleanup(self):
        assets, target = self.root / "assets", self.root / "weights"
        assets.mkdir()
        payloads = {}
        for name, checkpoints in downloader.WEIGHT_FILES.items():
            src = self.root / f"src-{name}"
            _tar(src, dict.fromkeys(checkpoints, b"synthetic"))
            payloads[name] = src.read_bytes()
        payloads[downloader.REF_ASSET] = b"synthetic"
        checksums = [f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in sorted(payloads.items())]
        (assets / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="ascii")
        calls = []

        def fake_fetch(repo, filename, revision, directory, endpoint):
            calls.append((repo, filename, revision, endpoint))
            dest = Path(directory) / filename
            dest.write_bytes(payloads[filename])
            return dest

        with patch.object(downloader, "ASSETS_DIR", assets), patch.object(downloader, "_fetch_hf_weight", fake_fetch):
            code, console = _invoke(
                downloader.main,
                ["--weights", "--weights-dir", target, "--full-only", "--hf-endpoint", "https://mirror.example/"],
            )
            self.assertEqual(code, 0, console)
        self.assertEqual(
            calls,
            [
                (downloader.DEFAULT_REPO, downloader.FULL_ASSET, downloader.DEFAULT_REVISION, "https://mirror.example"),
                (downloader.DEFAULT_REPO, downloader.REF_ASSET, downloader.DEFAULT_REVISION, "https://mirror.example"),
            ],
        )
        self.assertFalse((target / ".downloads").exists())
        self.assertEqual((target / "ref_bank.safetensors").read_bytes(), b"synthetic")


class AssetSchemaTests(unittest.TestCase):
    def test_bundle_and_pixai_meta(self):
        assets = ROOT / "assets"
        bundle = json.loads((assets / "bundle.json").read_text(encoding="utf-8"))
        self.assertTrue({"version", "model_name", "v5_independent", "domain_id_independent", "default_mode",
                         "operating_points", "n_trainpool", "cascade", "modes"} <= set(bundle))
        self.assertEqual(bundle["n_trainpool"], 12284)
        self.assertEqual(bundle["default_mode"], "auto")
        self.assertEqual(set(bundle["modes"]), {"fast", "full"})
        meta = json.loads((assets / "pixai_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(set(meta), {"tag_ids", "tag_names", "use_minus1", "corner_v"})
        self.assertEqual(len(meta["tag_ids"]), len(meta["tag_names"]))
        self.assertGreater(len(meta["tag_ids"]), 0)

    def test_checksum_manifest(self):
        lines = (ROOT / "assets" / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}  [a-z0-9.-]+", line) for line in lines))
        self.assertEqual({line.split()[1] for line in lines}, {*downloader.WEIGHT_FILES, downloader.REF_ASSET})


if __name__ == "__main__":
    unittest.main()
