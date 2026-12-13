"""Check the B1 gloss source and the generated lexicon against the pre-B1 base."""

import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import apply_ja_glosses as build


PRE_B1 = "53af88d4876b432d532a0d0d5412ac4e4e90ef68"


def rows(content):
    return [
        line.split("\t")
        for line in content.splitlines()
        if line and not line.startswith("#")
    ]


def lexicon_key(row):
    return row[0], row[1], row[3], row[4]


class B1GlossTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = subprocess.check_output(
            ["git", "show", f"{PRE_B1}:{build.JA_TSV.relative_to(build.REPO_ROOT)}"],
            cwd=build.REPO_ROOT,
        )
        cls.generated = build.JA_TSV.read_bytes()
        header, *source_rows = rows(build.B1_GLOSS_TSV.read_text(encoding="utf-8"))
        if header != ["surface", "variant", "decided_upos", "upos_mask", "counterpart"]:
            raise ValueError("Unexpected B1 header")
        cls.source = {}
        for surface, variant, decided, mask, gloss in source_rows:
            key = surface, variant, decided, mask
            if key in cls.source or gloss in ("", "-") or gloss != gloss.strip():
                raise ValueError(f"Duplicate key or empty/unclean B1 gloss: {key!r}")
            cls.source[key] = gloss

    def test_reviewed_potentials_keep_their_meaning(self):
        for surface, gloss in {
            "曲がれる": "能轉彎",
            "尊べる": "能敬重",
            "奮い起せる": "能鼓起",
            "差出せる": "能遞交",
            "縛れる": "能綁",
            "推せる": "可以推薦",
            "ほりおこせる": "能挖出",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "VERB", "VERB")), gloss)

    def test_independent_ichidan_verbs_keep_ordinary_meaning(self):
        for surface, gloss in {
            "にえる": "煮熟",
            "失せる": "消失",
            "似せる": "模仿",
            "爆ぜる": "爆裂",
            "立ち遅れる": "落後",
        }.items():
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", "VERB", "VERB")), gloss)

    def test_reviewed_glosses_are_specific(self):
        for surface, pos, gloss in (
            ("扱使う", "VERB", "過度使喚"),
            ("敵前", "NOUN", "敵軍面前"),
            ("ハンザキ", "NOUN", "日本大鯢"),
        ):
            with self.subTest(surface=surface):
                self.assertEqual(self.source.get((surface, "ja", pos, pos)), gloss)

    def test_deferred_entries_keep_their_original_lexicon_rows(self):
        for surface in ("まんざら", "浜", "濱"):
            with self.subTest(surface=surface):
                self.assertFalse(any(key[0] == surface for key in self.source))

    def test_b1_only_fills_unique_empty_rows_with_first_party_glosses(self):
        before = rows(self.original.decode("utf-8"))
        after = rows(self.generated.decode("utf-8"))
        self.assertEqual(len(before), len(after))
        applied_keys = Counter()
        for old, new in zip(before, after):
            key = lexicon_key(old)
            self.assertEqual(old[:6], new[:6], key)
            if key in self.source:
                self.assertEqual(old[6], "-", key)
                self.assertEqual(new[6], self.source[key], key)
                expected_meta = old[7] if old[7] != "-" else ""
                if "src=first_party_mit" not in expected_meta.split(";"):
                    expected_meta = ";".join(filter(None, (expected_meta, "src=first_party_mit")))
                self.assertEqual(new[7], expected_meta, key)
                applied_keys[key] += 1
            else:
                self.assertEqual(old, new, key)
        self.assertEqual(applied_keys, Counter({key: 1 for key in self.source}))

    def test_rebuild_from_pre_b1_is_byte_identical_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "ja.tsv"
            target.write_bytes(self.original)
            with patch.object(build, "JA_TSV", target), redirect_stdout(StringIO()) as output:
                self.assertEqual(build.main(), 0)
                self.assertEqual(target.read_bytes(), self.generated)
                output.seek(0)
                output.truncate()
                self.assertEqual(build.main(), 0)
                self.assertIn("updated=0, inserted=0", output.getvalue())
            self.assertEqual(target.read_bytes(), self.generated)


if __name__ == "__main__":
    unittest.main()
