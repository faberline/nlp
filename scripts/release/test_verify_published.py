import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import verify_published as verifier


class PublishedReleaseTest(unittest.TestCase):
    repository = "faberline/nlp"
    version = "0.1.1"
    tag = "v" + version
    commit = "a" * 40
    target = "aarch64-apple-darwin"

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.ci = self.root / "native-tested-ci-package"
        self.ci.mkdir()
        self.legacy = self.root / "comparison-commands"
        self.files = {}
        checksums = []
        for target, extension in verifier.TARGETS.items():
            name = f"nlp-{self.version}-{target}{extension}"
            payload = f"package for {target}".encode("ascii")
            line = f"{self.digest(payload)}  {name}\n".encode("ascii")
            self.files[name] = payload
            self.files[name + ".sha256"] = line
            checksums.append(line)
            if target == self.target:
                self.archive = name
                self.sidecar = name + ".sha256"
        self.files["SHA256SUMS"] = b"".join(checksums)
        for name in (self.archive, self.sidecar):
            (self.ci / name).write_bytes(self.files[name])

    @staticmethod
    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    def metadata(self):
        return {
            "id": 25, "tag_name": self.tag, "immutable": True, "draft": False, "prerelease": False,
            "published_at": "2026-01-01T00:00:00Z",
            "html_url": f"https://github.com/{self.repository}/releases/tag/{self.tag}",
            "assets": [
                {"name": name, "state": "uploaded", "size": len(raw), "digest": "sha256:" + self.digest(raw),
                 "browser_download_url": f"https://github.com/{self.repository}/releases/download/{self.tag}/{name}"}
                for name, raw in self.files.items()
            ],
        }

    def download(self, asset, dest):
        dest.write_bytes(self.files[asset["name"]])

    def run_verifier(self, release):
        return verifier.verify_published(
            release, self.repository, self.tag, self.commit, self.version, self.target, self.ci, self.legacy,
        )

    def test_native_verification_receives_only_public_download_copies(self):
        def native(archive_path, sidecar_path, target, commit, version, legacy_dir):
            self.assertNotEqual(archive_path.parent, self.ci)
            self.assertEqual(archive_path.read_bytes(), self.files[self.archive])
            self.assertEqual(sidecar_path.read_bytes(), self.files[self.sidecar])
            self.assertEqual((target, commit, version, legacy_dir),
                             (self.target, self.commit, self.version, self.legacy))
            return {"native_smoke_passed": True}

        with patch.object(verifier, "download", side_effect=self.download) as download, \
                patch.object(verifier, "verify_native", side_effect=native):
            receipt = self.run_verifier(self.metadata())
        self.assertEqual([call.args[0]["name"] for call in download.call_args_list],
                         [self.archive, self.sidecar, "SHA256SUMS"])
        self.assertEqual(receipt["release_id"], 25)
        self.assertEqual(receipt["source_commit"], self.commit)
        self.assertEqual(receipt["version"], self.version)
        self.assertTrue(receipt["matches_ci_artifact"])
        self.assertEqual(len(receipt["archive_checksums"]), 3)

    def test_rejects_mutable_unpublished_and_wrong_tag_before_download(self):
        for patch_fields in ({"immutable": False}, {"draft": True}, {"prerelease": True},
                             {"published_at": None}, {"tag_name": "v0.0.0"}):
            with self.subTest(patch_fields=patch_fields), patch.object(verifier, "download") as download:
                with self.assertRaisesRegex(ValueError, "published immutable"):
                    self.run_verifier(self.metadata() | patch_fields)
                download.assert_not_called()

    def test_rejects_missing_duplicate_and_noncanonical_assets(self):
        missing, duplicate, redirected = (self.metadata() for _ in range(3))
        missing["assets"].pop()
        duplicate["assets"].append(duplicate["assets"][0])
        redirected["assets"][0]["browser_download_url"] = "https://example.org/archive"
        for release in (missing, duplicate, redirected):
            with patch.object(verifier, "download") as download:
                with self.assertRaisesRegex(ValueError, "asset"):
                    self.run_verifier(release)
                download.assert_not_called()

    def test_rejects_incomplete_download(self):
        release = self.metadata()
        self.files[self.archive] = b"partial"
        with patch.object(verifier, "download", side_effect=self.download):
            with self.assertRaisesRegex(ValueError, "asset metadata"):
                self.run_verifier(release)

    def test_rejects_incomplete_or_duplicate_manifest(self):
        manifest = self.files["SHA256SUMS"]
        lines = manifest.splitlines(keepends=True)
        for change, error in ((b"".join(lines[:-1]), "all three targets"),
                              (manifest + lines[0], "repeated checksum")):
            self.files["SHA256SUMS"] = change
            with patch.object(verifier, "download", side_effect=self.download):
                with self.assertRaisesRegex(ValueError, error):
                    self.run_verifier(self.metadata())

    def test_rejects_wrong_individual_checksum(self):
        self.files[self.sidecar] = f'{"0" * 64}  {self.archive}\n'.encode("ascii")
        with patch.object(verifier, "download", side_effect=self.download):
            with self.assertRaisesRegex(ValueError, "individual checksum"):
                self.run_verifier(self.metadata())

    def test_rejects_coherent_public_files_that_differ_from_ci(self):
        changed = b"not the native-tested artifact"
        old_line = self.files[self.sidecar]
        new_line = f"{self.digest(changed)}  {self.archive}\n".encode("ascii")
        self.files[self.archive] = changed
        self.files[self.sidecar] = new_line
        self.files["SHA256SUMS"] = self.files["SHA256SUMS"].replace(old_line, new_line)
        with patch.object(verifier, "download", side_effect=self.download), \
                patch.object(verifier, "verify_native") as native:
            with self.assertRaisesRegex(ValueError, "differs from the native-tested CI artifact"):
                self.run_verifier(self.metadata())
            native.assert_not_called()

    def test_source_requires_both_checkout_and_peeled_tag_to_match(self):
        (self.root / "Cargo.toml").write_text(f'[workspace.package]\nversion = "{self.version}"\n')
        with patch.object(verifier, "ROOT", self.root), \
                patch.object(verifier.subprocess, "check_output", side_effect=[self.commit, "b" * 40]) as git:
            with self.assertRaisesRegex(ValueError, "pinned source commit"):
                verifier.source_version(self.tag, self.commit)
        self.assertEqual(git.call_args.args[0], ["git", "rev-parse", "--verify", f"refs/tags/{self.tag}^{{commit}}"])


if __name__ == "__main__":
    unittest.main()
