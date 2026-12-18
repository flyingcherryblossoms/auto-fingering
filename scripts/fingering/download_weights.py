"""Download pre-trained auto-fingering V2.9 weights from GitHub Releases (ONNX lite) or HuggingFace Hub (.pt).

Default mode (`--source auto`):
  1. Downloads the lightweight ONNX release bundle (`auto-fingering-v2.9-onnx.tar.gz`) from
     GitHub Releases using only the Python standard library (zero extra packages required),
     verifies its SHA-256 checksum if published alongside the asset, and extracts it into
     `<target-dir>/onnx/`.
  2. If the GitHub Release asset is unavailable and `huggingface_hub` is installed, falls back
     to downloading the PyTorch checkpoints from HuggingFace Hub (`strike333/auto-fingering-v2`).

Examples:
  python3 scripts/fingering/download_weights.py
  python3 scripts/fingering/download_weights.py --source github-release --release-tag weights-v2.9-onnx
  python3 scripts/fingering/download_weights.py --source huggingface --target-dir models/local-service
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_GITHUB_REPO = "sunstrikes/auto-fingering"
DEFAULT_RELEASE_TAG = "weights-v2.9-onnx"
DEFAULT_ASSET_NAME = "auto-fingering-v2.9-onnx.tar.gz"
DEFAULT_HF_REPO = "strike333/auto-fingering-v2"


def _build_request(url: str, token: str | None = None, accept: str | None = None) -> urllib.request.Request:
    headers = {"User-Agent": "auto-fingering-weights-downloader/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if accept:
        headers["Accept"] = accept
    return urllib.request.Request(url, headers=headers)


def _download_to_file(url: str, dest: Path, token: str | None = None, timeout: int = 120) -> None:
    req = _build_request(url, token=token)
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        total_raw = resp.headers.get("Content-Length")
        total = int(total_raw) if total_raw and total_raw.isdigit() else 0
        downloaded = 0
        last_pct = -1
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 // total)
                if pct >= last_pct + 20 or pct == 100:
                    last_pct = pct
                    print(
                        f"  downloading {dest.name}: {downloaded / (1024 * 1024):.1f} / "
                        f"{total / (1024 * 1024):.1f} MiB ({pct}%)",
                        flush=True,
                    )


def _fetch_optional_sha256(sha_url: str, token: str | None = None, timeout: int = 30) -> str | None:
    try:
        req = _build_request(sha_url, token=token)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", errors="replace").strip()
        if not text:
            return None
        first_token = text.split()[0].strip().lower()
        if len(first_token) == 64 and all(c in "0123456789abcdef" for c in first_token):
            return first_token
    except Exception:
        return None
    return None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar_gz(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel_name = Path(member.name).name
            if not rel_name or rel_name in (".", "..") or rel_name.startswith("."):
                continue
            target = (dest_dir / rel_name).resolve()
            if target.parent != dest_resolved:
                raise RuntimeError(f"Refusing unsafe archive member path: {member.name!r}")
            src = tf.extractfile(member)
            if src is None:
                continue
            with src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def _verify_onnx_dir(onnx_dir: Path) -> int:
    manifest_path = onnx_dir / "manifest.json"
    if not manifest_path.exists():
        raise RuntimeError(f"Extracted archive is missing manifest.json in {onnx_dir}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if data.get("format") != "onnx-v1":
        raise RuntimeError(f"Unexpected manifest format in {manifest_path}: {data.get('format')!r}")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise RuntimeError(f"Manifest contains no models: {manifest_path}")
    for entry in models:
        for key in ("file", "pair_file"):
            rel = entry.get(key)
            if rel and not (onnx_dir / rel).exists():
                raise RuntimeError(f"Missing model file {rel} referenced by {manifest_path}")
    return len(models)


def download_from_github_release(
    target_dir: Path,
    github_repo: str = DEFAULT_GITHUB_REPO,
    release_tag: str = DEFAULT_RELEASE_TAG,
    asset_name: str = DEFAULT_ASSET_NAME,
    release_url: str | None = None,
    expected_sha256: str | None = None,
    token: str | None = None,
) -> Path:
    url = release_url or f"https://github.com/{github_repo}/releases/download/{release_tag}/{asset_name}"
    sha_url = f"{url}.sha256"
    onnx_dir = target_dir / "onnx"

    print(f"Downloading ONNX lightweight bundle from {url} ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="af-onnx-dl-") as tmp:
        tmp_dir = Path(tmp)
        archive_path = tmp_dir / Path(url.split("?")[0]).name
        _download_to_file(url, archive_path, token=token)

        expected = (expected_sha256 or "").strip().lower() or _fetch_optional_sha256(sha_url, token=token)
        actual = _file_sha256(archive_path)
        if expected:
            if actual != expected:
                raise RuntimeError(
                    f"SHA-256 mismatch for {archive_path.name}: expected {expected}, got {actual}"
                )
            print(f"Verified SHA-256 checksum ({actual[:16]}...)", flush=True)

        stage_dir = tmp_dir / "extracted"
        _safe_extract_tar_gz(archive_path, stage_dir)
        model_count = _verify_onnx_dir(stage_dir)

        target_dir.mkdir(parents=True, exist_ok=True)
        # Preserve any existing .coreml-cache directory across re-downloads
        coreml_cache = onnx_dir / ".coreml-cache"
        saved_cache: Path | None = None
        if coreml_cache.exists():
            saved_cache = tmp_dir / ".coreml-cache"
            shutil.move(str(coreml_cache), str(saved_cache))
        if onnx_dir.exists():
            shutil.rmtree(onnx_dir)
        shutil.move(str(stage_dir), str(onnx_dir))
        if saved_cache is not None and saved_cache.exists():
            shutil.move(str(saved_cache), str(onnx_dir / ".coreml-cache"))

    print(f"Installed ONNX lightweight ensemble ({model_count} models) -> {onnx_dir}", flush=True)
    return onnx_dir


def download_from_huggingface(
    target_dir: Path,
    repo_id: str = DEFAULT_HF_REPO,
    revision: str | None = None,
    token: str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(target_dir),
        token=token,
    )
    print(f"Downloaded ensemble weights from HuggingFace ({repo_id}) -> {local_dir}", flush=True)
    return Path(local_dir)


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--source",
        choices=("auto", "github-release", "huggingface"),
        default=os.environ.get("FINGERING_WEIGHTS_SOURCE", "auto"),
        help="Weight source: 'github-release' (ONNX lite), 'huggingface' (.pt), or 'auto' (Release first, then HF).",
    )
    cli.add_argument("--target-dir", type=Path, default=Path("models/local-service"))
    cli.add_argument("--github-repo", default=os.environ.get("FINGERING_GITHUB_REPO", DEFAULT_GITHUB_REPO))
    cli.add_argument("--release-tag", default=os.environ.get("FINGERING_RELEASE_TAG", DEFAULT_RELEASE_TAG))
    cli.add_argument("--asset-name", default=os.environ.get("FINGERING_RELEASE_ASSET", DEFAULT_ASSET_NAME))
    cli.add_argument("--release-url", default=os.environ.get("FINGERING_RELEASE_URL") or None)
    cli.add_argument("--sha256", default=os.environ.get("FINGERING_RELEASE_SHA256") or None)
    cli.add_argument("--repo-id", default=os.environ.get("FINGERING_HF_REPO", DEFAULT_HF_REPO))
    cli.add_argument("--revision", default=None)
    args = cli.parse_args(argv)

    gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None
    hf_token = os.environ.get("HF_TOKEN") or None

    if args.source == "github-release":
        download_from_github_release(
            target_dir=args.target_dir,
            github_repo=args.github_repo,
            release_tag=args.release_tag,
            asset_name=args.asset_name,
            release_url=args.release_url,
            expected_sha256=args.sha256,
            token=gh_token,
        )
        return 0

    if args.source == "huggingface":
        download_from_huggingface(
            target_dir=args.target_dir,
            repo_id=args.repo_id,
            revision=args.revision,
            token=hf_token,
        )
        return 0

    # auto: try lightweight GitHub Release ONNX bundle first, fall back to HuggingFace if unavailable
    try:
        download_from_github_release(
            target_dir=args.target_dir,
            github_repo=args.github_repo,
            release_tag=args.release_tag,
            asset_name=args.asset_name,
            release_url=args.release_url,
            expected_sha256=args.sha256,
            token=gh_token,
        )
        return 0
    except (urllib.error.URLError, urllib.error.HTTPError, OSError, RuntimeError) as gh_err:
        print(
            f"[warn] GitHub Release ONNX bundle unavailable ({gh_err}); trying HuggingFace fallback...",
            file=sys.stderr,
            flush=True,
        )
        try:
            download_from_huggingface(
                target_dir=args.target_dir,
                repo_id=args.repo_id,
                revision=args.revision,
                token=hf_token,
            )
            return 0
        except ImportError:
            print(
                f"[error] GitHub Release download failed ({gh_err}) and `huggingface_hub` is not installed for fallback.\n"
                f"  Ensure the ONNX bundle is uploaded to GitHub Release '{args.release_tag}' "
                f"in {args.github_repo}, or install `huggingface_hub`.",
                file=sys.stderr,
            )
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
