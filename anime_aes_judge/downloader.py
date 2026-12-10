"""Fetch checksum-verified judge weights and revision-pinned public backbones."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import time
from collections.abc import Collection
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib import error, parse, request

from . import ASSETS_DIR

DEFAULT_REPO = "roverstargazer1-max/anime-aes-judge"
DEFAULT_TAG = "v1.0.0"
REF_ASSET = "anime-aes-judge-ref-bank-v1.0.0.safetensors"
FULL_ASSET = "anime-aes-judge-full6-weights-v1.0.0.tar"
FAST_ASSET = "anime-aes-judge-fast5-extra-weights-v1.0.0.tar"
WEIGHT_FILES = {
    FULL_ASSET: (
        "ckpts/exp08_gated_nonswin_expert.pt",
        "ckpts/exp10_gated_all5_focal_margin.pt",
        "ckpts/exp17_mkl6.pt",
        "ckpts/exp18_filmres6_cl.pt",
        "ckpts/exp19_xattn6_clean.pt",
    ),
    FAST_ASSET: (
        "ckpts/exp07_gated_all5_v1.pt",
        "ckpts/exp09_gated_all5_debias_bt.pt",
        "ckpts/exp11_xattn_transformer_all5.pt",
        "ckpts/exp12_multikernel_all5.pt",
        "ckpts/exp14_cl_denoised_filmres.pt",
        "ckpts/exp16_multikernel_tuned.pt",
    ),
}

_CHUNK = 4 << 20


@dataclass(frozen=True)
class Backbone:
    repo: str
    revision: str
    folder: str
    files: tuple[str, ...]
    notices: tuple[str, ...] = ()


NAFLEX = Backbone(
    "google/siglip2-so400m-patch16-naflex",
    "cc24074f717b612951c2dead130904ab9b65a81e",
    "evaluation/ricecake-siglip2/vision",
    ("config.json", "preprocessor_config.json", "model.safetensors"),
)
PIXAI = Backbone(
    "pixai-labs/pixai-tagger-v1.0",
    "9fe10addf9326e292da8a85a98ea74cd91b41771",
    "pixai",
    ("config.json", "preprocessor_config.json", "model.safetensors", "tagger_pipeline.py"),
)
BACKBONES = (
    Backbone(
        "SmilingWolf/wd-swinv2-tagger-v3",
        "627aef95638667ddcaa3ac8ae625e88ea5b02f51",
        "danbooru/backbone",
        ("config.json", "model.safetensors"),
    ),
    Backbone(
        "aipracticecafe/danbooru-aes-cls",
        "492bdc14c17a5bd725d9a7325ce80a05ae7055fc",
        "danbooru",
        ("aesthetic_classifier.pth",),
    ),
    Backbone(
        "google/siglip2-base-patch16-224",
        "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "siglip",
        (
            "config.json", "preprocessor_config.json", "model.safetensors",
            "special_tokens_map.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
        ),
    ),
    Backbone(
        "ricecake/anime-aesthetic-nafcsd",
        "528433d4380be39baa4c23c01fa79ca0173c2221",
        "evaluation/ricecake",
        (
            "csd/csd_vit_l_style_fp32.safetensors", "heads/aesthetic.safetensors",
            "heads/watermark.safetensors", "scorer.py",
        ),
        ("LICENSE", "THIRD_PARTY_NOTICES.md"),
    ),
    Backbone(
        "Jannchie/silva-aesthetic",
        "666cf1c24479460cc86296bbf01300fa4a2b0a33",
        "evaluation/silva",
        ("model.safetensors",),
    ),
    Backbone(
        "Veritone/siglip2-so400m-patch14-384-vision",
        "51650fe624262cdb1ba67206c20394c4bf755611",
        "evaluation/silva-vision",
        ("config.json", "preprocessor_config.json", "model.safetensors"),
    ),
    NAFLEX,
    PIXAI,
)


def _present(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _missing(folder: Path, files: Collection[str]) -> list[Path]:
    return [folder / name for name in files if not _present(folder / name)]


def missing_backbones(models_dir: Path, *, need_pixai: bool) -> list[Path]:
    """Return missing or empty runtime files; pre-existing installations are reusable."""
    return [
        path
        for item in BACKBONES
        if need_pixai or item != PIXAI
        for path in _missing(Path(models_dir) / item.folder, item.files)
    ]


def _manifest() -> dict[str, str]:
    expected = {*WEIGHT_FILES, REF_ASSET}
    result = {}
    for line in (ASSETS_DIR / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-fA-F0-9]{64})  ([^\s]+)", line)
        if not match:
            raise ValueError("Invalid SHA256SUMS.txt line")
        digest, name = match.groups()
        if name not in expected or name in result:
            raise ValueError("Unexpected or duplicate asset in SHA256SUMS.txt")
        result[name] = digest.lower()
    if set(result) != expected:
        raise ValueError("SHA256SUMS.txt is missing release assets")
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _release_assets(full_only: bool) -> tuple[str, ...]:
    return (FULL_ASSET, REF_ASSET) if full_only else (FULL_ASSET, FAST_ASSET, REF_ASSET)


def _range_response(response, offset: int) -> tuple[str, int | None]:
    if response.status == 206:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if match is None:
            raise OSError("Invalid Content-Range response")
        start, stop, total = map(int, match.groups())
        if start != offset or not start <= stop < total:
            raise OSError("Server returned a different range")
        return ("ab" if offset else "wb"), total
    if response.status != 200:
        raise OSError(f"Unexpected HTTP status {response.status}")
    size = response.headers.get("Content-Length")
    return "wb", int(size) if size and size.isdecimal() else None


def _download_asset(url: str, path: Path, digest: str) -> None:
    """Resume public HTTP release downloads; only a manifest match counts as complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if _present(path) and sha256(path) == digest:
        return
    part = path.with_name(path.name + ".part")
    if _present(part) and sha256(part) == digest:
        part.replace(path)
        return

    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Accept-Encoding": "identity", "User-Agent": "anime-aes-judge"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with request.urlopen(request.Request(url, headers=headers), timeout=45) as response:
                mode, total = _range_response(response, offset)
                transferred = offset if mode == "ab" else 0
                print(f"Downloading {path.name} from {transferred / 2**20:.1f} MiB", flush=True)
                updated = time.monotonic()
                with part.open(mode) as out:
                    for block in iter(lambda: response.read(_CHUNK), b""):
                        out.write(block)
                        transferred += len(block)
                        if time.monotonic() - updated >= 2:
                            progress = f"{transferred / 2**20:.1f}"
                            if total is not None:
                                progress += f"/{total / 2**20:.1f}"
                            print(f"  {path.name}: {progress} MiB", flush=True)
                            updated = time.monotonic()
            if total is not None and transferred != total:
                raise OSError("Response ended before the complete asset was received")
            if sha256(part) != digest:
                part.unlink()
                raise OSError("SHA-256 mismatch; discarded the damaged download")
            part.replace(path)
            return
        except (OSError, HTTPException) as exc:
            if isinstance(exc, error.HTTPError):
                if exc.code == 416 and offset:
                    part.unlink(missing_ok=True)
                elif exc.code in {401, 403, 404}:
                    raise OSError(f"{path.name}: HTTP {exc.code}; check --repo and --tag") from None
            if attempt == 3:
                raise OSError(f"{path.name}: download failed ({exc})") from None
            print(f"  {path.name}: transfer interrupted, retrying", flush=True)
            time.sleep(1 + attempt)


def _member_parts(name: str) -> tuple[str, ...]:
    parts = tuple(name.split("/"))
    reserved = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    reserved.update(f"{prefix}{i}" for prefix in ("COM", "LPT") for i in "123456789¹²³")
    for part in parts:
        if (
            not part or part in {".", ".."} or part.endswith((".", " "))
            or any(c in '<>:"\\|?*' or ord(c) < 32 for c in part)
            or part.partition(".")[0].rstrip(" ").upper() in reserved
        ):
            raise ValueError("Unsafe member path in weights archive")
    return parts


def _copy_atomic(source, target: Path) -> None:
    """Do not leave partial files at names accepted by --check."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".install-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            shutil.copyfileobj(source, out, length=_CHUNK)
        os.replace(temp, target)
    finally:
        Path(temp).unlink(missing_ok=True)


def safe_extract_tar(archive: Path, destination: Path, expected: Collection[str] | None = None) -> None:
    """Validate all member names/types before streaming any file. Never restore tar metadata."""
    destination = Path(destination).resolve()
    expected_set = set(expected) if expected is not None else None
    with tarfile.open(archive, "r:") as tar:
        files = {}
        seen = set()
        for member in tar.getmembers():
            name = member.name
            parts = _member_parts(name)
            folded = "/".join(parts).casefold()
            if folded in seen or not (member.type in (tarfile.REGTYPE, tarfile.AREGTYPE, tarfile.DIRTYPE)):
                raise ValueError("Duplicate or non-regular member in weights archive")
            seen.add(folded)
            if member.isdir():
                if expected_set is not None and not any(p.startswith(name + "/") for p in expected_set):
                    raise ValueError("Unexpected directory in weights archive")
                continue
            target = destination.joinpath(*parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError("Archive member resolves outside the weights directory")
            if expected_set is not None and name not in expected_set:
                raise ValueError("Unexpected file in weights archive")
            files[name] = member, target
        if expected_set is not None and set(files) != expected_set:
            raise ValueError("Weights archive is missing expected checkpoint files")
        for member, target in files.values():
            with tar.extractfile(member) as source:
                _copy_atomic(source, target)


def _install_weights(args) -> None:
    names = _release_assets(args.full_only)
    manifest = _manifest()
    weights = args.weights_dir
    if args.from_local_dir is not None:
        sources = {name: args.from_local_dir / name for name in names}
    else:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo):
            raise ValueError("--repo must be an owner/repository slug")
        if any(part in {".", ".."} for part in args.repo.split("/")):
            raise ValueError("--repo must be an owner/repository slug")
        if not args.tag or args.tag in {".", ".."}:
            raise ValueError("--tag must be a release tag")
        root = f"https://github.com/{args.repo}/releases/download/{parse.quote(args.tag, safe='')}"
        sources = {name: weights / ".downloads" / name for name in names}
        for name, source in sources.items():
            _download_asset(f"{root}/{name}", source, manifest[name])

    for name, source in sources.items():
        if not source.is_file():
            raise FileNotFoundError(f"Missing release asset: {name}")
        if sha256(source) != manifest[name]:
            raise ValueError(f"SHA-256 mismatch: {name}")
        print(f"SHA-256 OK  {name}", flush=True)

    for name, source in sources.items():
        if name == REF_ASSET:
            with source.open("rb") as file:
                _copy_atomic(file, weights / "ref_bank.safetensors")
            print("Installed ref_bank.safetensors", flush=True)
        else:
            safe_extract_tar(source, weights, WEIGHT_FILES[name])
            print(f"Extracted {len(WEIGHT_FILES[name])} checkpoints from {name}", flush=True)

    if args.from_local_dir is None:
        for source in sources.values():
            source.unlink()
        folder = weights / ".downloads"
        if not any(folder.iterdir()):
            folder.rmdir()


def extract_naflex_vision(source: Path, destination: Path) -> None:
    """Copy only vision_model.* tensors and the corresponding vision/preprocessor configs."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = Path(source)
    destination = Path(destination)
    full_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config = full_config.get("vision_config")
    if not isinstance(config, dict) or config.get("model_type") != "siglip2_vision_model":
        raise ValueError("NaFlex source is missing the SigLIP 2 vision config")
    config = {**config, "architectures": ["Siglip2VisionModel"]}
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".vision-", dir=destination) as temp:
        staging = Path(temp)
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as store:
            vision = {key: store.get_tensor(key) for key in store.keys() if key.startswith("vision_model.")}
            if not vision:
                raise ValueError("NaFlex source contains no vision_model tensors")
            save_file(vision, staging / "model.safetensors")
            del vision
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        shutil.copyfile(source / "preprocessor_config.json", staging / "preprocessor_config.json")
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            (staging / name).replace(destination / name)


def _download_backbones(models_dir: Path, endpoint: str | None, no_pixai: bool) -> None:
    from huggingface_hub import hf_hub_download

    if endpoint:
        url = parse.urlsplit(endpoint)
        if url.scheme not in {"https", "http"} or not url.hostname or url.username or url.query or url.fragment:
            raise ValueError("--hf-endpoint must be an HTTP(S) base URL without credentials")
        endpoint = endpoint.rstrip("/")

    def fetch(item: Backbone, filename: str, directory: Path) -> None:
        print(f"Downloading {item.repo}@{item.revision[:12]} / {filename}", flush=True)
        try:
            hf_hub_download(
                repo_id=item.repo, filename=filename, revision=item.revision,
                local_dir=directory, endpoint=endpoint, token=False,
            )
        except Exception as exc:
            raise RuntimeError(f"{item.repo}/{filename}: {exc}") from None

    for item in BACKBONES:
        if no_pixai and item == PIXAI:
            continue
        folder = models_dir / item.folder
        missing = _missing(folder, item.files)
        if not missing:
            print(f"Present  {item.repo}", flush=True)
            continue
        if item == NAFLEX:
            parent = folder.parent.resolve()
            if not parent.is_relative_to(models_dir.resolve()):
                raise ValueError("NaFlex staging directory resolves outside --models-dir")
            parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".naflex-source-", dir=parent) as temp:
                staging = Path(temp)
                for filename in item.files:
                    fetch(item, filename, staging)
                extract_naflex_vision(staging, folder)
        else:
            for filename in (*item.files, *item.notices):
                if not _present(folder / filename):
                    fetch(item, filename, folder)
        print(f"Installed {item.repo}", flush=True)


def configure_parser(parser: argparse.ArgumentParser) -> None:
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--weights", action="store_true", help="install Judge checkpoints and reference bank")
    action.add_argument("--backbones", action="store_true", help="install the pinned upstream backbones")
    action.add_argument("--all", action="store_true", help="install both weights and backbones")
    action.add_argument("--check", action="store_true", help="check local runtime files without downloading")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub release owner/repository")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="GitHub release tag")
    parser.add_argument("--from-local-dir", type=Path, help="verify and unpack weights already downloaded")
    parser.add_argument("--full-only", action="store_true", help="skip the fast5-extra checkpoint archive")
    parser.add_argument("--no-pixai", action="store_true", help="skip the PixAI backbone (fast mode only)")
    parser.add_argument("--hf-endpoint", default=os.environ.get("HF_ENDPOINT"), help="Hugging Face mirror base URL")


def run(args: argparse.Namespace) -> int:
    try:
        if args.check:
            archives = (FULL_ASSET,) if args.full_only else tuple(WEIGHT_FILES)
            required = ["ref_bank.safetensors", *(name for a in archives for name in WEIGHT_FILES[a])]
            weights = _missing(args.weights_dir, required)
            models = missing_backbones(args.models_dir, need_pixai=not args.no_pixai)
            for path in (*models, *weights):
                print(f"Missing: {path}", file=sys.stderr)
            if models or weights:
                print(f"Asset check failed: {len(models)} backbone files, {len(weights)} weight files missing.", file=sys.stderr)
                return 1
            print(f"Asset check OK: {sum(len(item.files) for item in BACKBONES if not args.no_pixai or item != PIXAI)} backbone files, {len(required)} weight files.")
            return 0
        if args.from_local_dir is not None and not (args.weights or args.all):
            raise ValueError("--from-local-dir requires --weights or --all")
        if args.weights or args.all:
            _install_weights(args)
        if args.backbones or args.all:
            _download_backbones(args.models_dir, args.hf_endpoint, args.no_pixai)
        return 0
    except (ImportError, OSError, ValueError, RuntimeError, tarfile.TarError) as exc:
        print(f"Download error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    configure_parser(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
