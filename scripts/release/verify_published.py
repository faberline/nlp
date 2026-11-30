#!/usr/bin/env python3
"""Verify the immutable public CPU download on this job's native platform."""

import argparse
import filecmp
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
import tarfile
import tempfile
from urllib.parse import quote
import zipfile


TARGETS = {
    "aarch64-apple-darwin": ".tar.gz",
    "x86_64-apple-darwin": ".tar.gz",
    "x86_64-pc-windows-msvc": ".zip",
}
ROOT = Path(__file__).resolve().parents[2]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as raw:
        for block in iter(lambda: raw.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_version(tag, commit):
    version = re.search(
        r'(?ms)^\[workspace\.package\]\n.*?^version\s*=\s*"([^"]+)"',
        (ROOT / "Cargo.toml").read_text(encoding="utf-8"),
    ).group(1)
    if tag != f"v{version}" or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("tag, workspace version or source SHA is invalid")
    for ref in ("HEAD", f"refs/tags/{tag}^{{commit}}"):
        if subprocess.check_output(["git", "rev-parse", "--verify", ref], cwd=ROOT, text=True).strip() != commit:
            raise ValueError(f"{ref} does not identify the pinned source commit")
    return version


def release_assets(release, repository, tag, expected_names):
    page = f"https://github.com/{repository}/releases/tag/{quote(tag, safe='')}"
    if (
        release.get("tag_name") != tag
        or release.get("html_url") != page
        or release.get("immutable") is not True
        or release.get("draft") is not False
        or release.get("prerelease") is not False
        or not release.get("published_at")
        or not release.get("id")
    ):
        raise ValueError("expected the published immutable release for the pinned tag")

    prefix = f"https://github.com/{repository}/releases/download/{quote(tag, safe='')}/"
    assets = {}
    for asset in release["assets"]:
        name = asset["name"]
        if (
            name not in expected_names
            or name in assets
            or asset["browser_download_url"] != prefix + quote(name, safe="")
            or asset["state"] != "uploaded"
            or not isinstance(asset["size"], int)
            or asset["size"] <= 0
        ):
            raise ValueError(f"unexpected release asset: {name}")
        assets[name] = asset
    if assets.keys() != expected_names:
        raise ValueError("release does not have the seven expected assets")
    return assets


def download(asset, dest):
    # No API credentials on the browser download or its CDN redirects.
    subprocess.run([
        "curl", "--disable", "--proto", "=https", "--proto-redir", "=https",
        "--fail", "--silent", "--show-error", "--location", "--retry", "2", "--retry-all-errors",
        "--connect-timeout", "20", "--max-time", "180", "--output", str(dest),
        asset["browser_download_url"],
    ], check=True)


def read_checksums(path):
    checksums = {}
    for line in path.read_text(encoding="ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9+_.-]+)", line)
        if not match or match[2] in checksums:
            raise ValueError(f"malformed or repeated checksum in {path.name}")
        checksums[match[2]] = match[1]
    return checksums


def verify_native(archive, sidecar, target, commit, version, legacy_dir):
    env = os.environ.copy()
    for key in ("GH_TOKEN", "GITHUB_TOKEN", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    subprocess.run([
        sys.executable, "-E", str(Path(__file__).with_name("verify.py")),
        str(archive), str(sidecar), target, commit, str(legacy_dir),
    ], env=env, check=True)

    # The shared verifier already checked the archive, inventory and notices.
    # Copy only the verified executable for explicit version and dictionary probes.
    ext = TARGETS[target]
    binary_name = "nlp.exe" if ext == ".zip" else "nlp"
    member = f"{archive.name[:-len(ext)]}/{binary_name}"
    if ext == ".zip":
        with zipfile.ZipFile(archive) as package:
            executable = package.read(member)
    else:
        with tarfile.open(archive, "r:gz") as package, package.extractfile(member) as binary:
            executable = binary.read()

    with tempfile.TemporaryDirectory(prefix="nlp-published-probe-") as scratch:
        binary = Path(scratch) / binary_name
        binary.write_bytes(executable)
        binary.chmod(0o755)
        if os.name == "nt":
            system_root = next((value for key, value in env.items() if key.upper() == "SYSTEMROOT"), None)
            if not system_root:
                raise RuntimeError("SystemRoot is required for the Windows system-only PATH")
            env["PATH"] = str(PureWindowsPath(system_root) / "System32")
        else:
            env["PATH"] = "/usr/bin:/bin"

        def run(*args, text=None):
            return subprocess.run(
                [str(binary), *args], input=text, cwd=scratch, env=env, capture_output=True,
                encoding="utf-8", timeout=30, check=True,
            ).stdout.strip()

        binary_version = run("--version")
        if binary_version != f"nlp {version}":
            raise ValueError(f"downloaded executable reported {binary_version!r}")
        translation = run("translate", "--target", "zh-Hant", "--source-hint", "ja", "--format", "text", text="信号")
        senses = json.loads(run("doc", "--ja-zh-senses", "かける", "VERB"))
        if (
            translation != "信號"
            or senses["schema"] != "nlp.ja-zh-hant-senses.v1"
            or not any(sense["id"] == "call" and sense["gloss"] == "打電話" for sense in senses["senses"])
        ):
            raise ValueError("downloaded executable failed the embedded dictionary probes")
    return {"reported_version": binary_version, "binary_sha256": hashlib.sha256(executable).hexdigest(),
            "dictionary": {"信号": translation, "かける/call": "打電話"}, "native_smoke_passed": True}


def verify_published(release, repository, tag, commit, version, target, ci_dir, legacy_dir):
    archives = {key: f"nlp-{version}-{key}{ext}" for key, ext in TARGETS.items()}
    names = set(archives.values())
    assets = release_assets(release, repository, tag, names | {n + ".sha256" for n in names} | {"SHA256SUMS"})
    archive_name = archives[target]
    sidecar_name = archive_name + ".sha256"
    with tempfile.TemporaryDirectory(prefix="nlp-public-release-") as scratch:
        dest = Path(scratch)
        digests = {}
        for name in (archive_name, sidecar_name, "SHA256SUMS"):
            asset = assets[name]
            path = dest / name
            download(asset, path)
            digest = file_sha256(path)
            if path.stat().st_size != asset["size"] or asset.get("digest") not in (None, f"sha256:{digest}"):
                raise ValueError(f"download does not match release asset metadata: {name}")
            digests[name] = digest

        sums = read_checksums(dest / "SHA256SUMS")
        expected = {archive_name: digests[archive_name]}
        if sums.keys() != names or sums[archive_name] != expected[archive_name]:
            raise ValueError("SHA256SUMS does not cover the native download and all three targets")
        if read_checksums(dest / sidecar_name) != expected:
            raise ValueError("individual checksum does not match the native download")
        for name in (archive_name, sidecar_name):
            if not filecmp.cmp(dest / name, ci_dir / name, shallow=False):
                raise ValueError(f"public release file differs from the native-tested CI artifact: {name}")
        native = verify_native(dest / archive_name, dest / sidecar_name, target, commit, version, legacy_dir)

    return {
        "release_id": release["id"], "release_url": release["html_url"], "immutable": True,
        "tag": tag, "source_commit": commit, "target": target, "version": version,
        "download_sha256": digests, "archive_checksums": sums, "matches_ci_artifact": True,
        **native,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repository", "tag", "commit"):
        parser.add_argument(name)
    parser.add_argument("target", choices=TARGETS)
    for name in ("release_json", "ci_dir", "legacy_dir", "receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    version = source_version(args.tag, args.commit)
    release = json.loads(args.release_json.read_text(encoding="utf-8"))
    result = verify_published(
        release, args.repository, args.tag, args.commit, version, args.target,
        args.ci_dir.resolve(), args.legacy_dir.resolve(),
    )
    args.receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified the public {args.tag} download on {args.target}.")


if __name__ == "__main__":
    main()
