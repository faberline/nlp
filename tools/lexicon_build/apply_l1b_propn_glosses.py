#!/usr/bin/env python3
"""Freeze L1b katakana PROPN (sem=person) selection and apply first-party MIT glosses to ja.tsv.

Reads:
  - crates/faberline-nlp/lexicon/data/ja.tsv
  - tools/lexicon_build/data/l1b_propn_selection_150.tsv
  - tools/lexicon_build/data/l1b_propn_mit_v1.tsv

Strict L1b rules:
  1. Selection is frozen from C1 9d17beb5 ja.tsv:
     - surface matches ^[\\u30A1-\\u30FA\\u30FC-\\u30FF]+$ (katakana_only)
     - variant == "ja", decided_upos == "PROPN", upos_mask == "PROPN"
     - counterpart == "-", and "sem=person" in meta.split(";")
     - sorted by (int(cost), surface.encode("utf-8")), top 150 (rank 1..150).
  2. Exact 150-row 1-to-1 alignment between selection and MIT gloss table.
  3. Join strictly by exact 4-tuple (surface, variant, decided_upos, upos_mask)
     with counterpart == "-".
  4. Preserve every existing cost, POS, mask, lemma, variant, sem=person,
     row count (70,827), row order, and already-populated glosses.
  5. Update ONLY counterpart and meta (append src=first_party_mit) on
     status == "GLOSSED" rows; leave UNGLOSSED_DOUBT rows untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
JA_TSV = REPO_ROOT / "crates" / "faberline-nlp" / "lexicon" / "data" / "ja.tsv"
SELECTION_TSV = Path(__file__).resolve().parent / "data" / "l1b_propn_selection_150.tsv"
MIT_GLOSS_TSV = Path(__file__).resolve().parent / "data" / "l1b_propn_mit_v1.tsv"

KATAKANA_ONLY_RE = re.compile(r"^[\u30A1-\u30FA\u30FC-\u30FF]+$")
FORBIDDEN_GENDER_TITLES = ("小姐", "先生", "夫人")
SELECTION_HEADER = (
    "# Selection rule: katakana_only, variant=ja, decided_upos=PROPN, "
    "upos_mask=PROPN, counterpart=-, sem=person; ordered by (cost, surface_utf8); "
    "top 150 from frozen C1 9d17beb5 ja.tsv"
)
SELECTION_COLUMNS = (
    "rank\tja_tsv_line\tsurface\tvariant\tcost\tdecided_upos\tupos_mask\t"
    "lemma\told_counterpart\told_meta"
)


def merge_meta(existing_meta: str, src_tag: str = "src=first_party_mit") -> str:
    parts: list[str] = []
    if existing_meta and existing_meta != "-":
        for p in existing_meta.split(";"):
            p = p.strip()
            if p and p not in parts:
                parts.append(p)
    if src_tag not in parts:
        parts.append(src_tag)
    return ";".join(parts) if parts else "-"


def freeze_selection() -> int:
    candidates: list[tuple[int, bytes, int, list[str]]] = []
    total_data_rows = 0

    with open(JA_TSV, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.rstrip("\n")
            if not raw.strip() or raw.startswith("#"):
                continue
            cols = raw.split("\t")
            if len(cols) != 8:
                raise ValueError(f"{JA_TSV}:{line_no}: expected 8 cols, got {len(cols)}")
            total_data_rows += 1
            surface, variant, cost_str, decided_upos, upos_mask, _lemma, counterpart, meta = cols
            if (
                KATAKANA_ONLY_RE.match(surface)
                and variant == "ja"
                and decided_upos == "PROPN"
                and upos_mask == "PROPN"
                and counterpart == "-"
                and "sem=person" in meta.split(";")
            ):
                candidates.append((int(cost_str), surface.encode("utf-8"), line_no, cols))

    if len(candidates) != 2016:
        raise RuntimeError(f"Expected 2016 matching C1 candidates, got {len(candidates)}")

    candidates.sort(key=lambda item: (item[0], item[1]))
    top_150 = candidates[:150]

    SELECTION_TSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SELECTION_TSV, "w", encoding="utf-8", newline="\n") as out:
        out.write(SELECTION_HEADER + "\n")
        out.write(SELECTION_COLUMNS + "\n")
        for rank, (_cost, _surf_bytes, line_no, cols) in enumerate(top_150, 1):
            surface, variant, cost_str, decided_upos, upos_mask, lemma, counterpart, meta = cols
            out.write(
                "\t".join(
                    [
                        str(rank),
                        str(line_no),
                        surface,
                        variant,
                        cost_str,
                        decided_upos,
                        upos_mask,
                        lemma,
                        counterpart,
                        meta,
                    ]
                )
                + "\n"
            )

    raw_bytes = SELECTION_TSV.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"Total ja.tsv data rows: {total_data_rows}")
    print(f"Matching katakana PROPN sem=person candidates: {len(candidates)}")
    print(f"Wrote top 150 selection to {SELECTION_TSV}")
    print(f"Selection bytes={len(raw_bytes)} sha256={sha}")
    return 0


def load_selection() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(SELECTION_TSV, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.rstrip("\n")
            if not raw.strip() or raw.startswith("#"):
                continue
            cols = raw.split("\t")
            if cols[0] == "rank":
                continue
            if len(cols) != 10:
                raise ValueError(f"{SELECTION_TSV}:{line_no}: expected 10 cols, got {len(cols)}")
            rows.append(
                {
                    "rank": cols[0],
                    "ja_tsv_line": cols[1],
                    "surface": cols[2],
                    "variant": cols[3],
                    "cost": cols[4],
                    "decided_upos": cols[5],
                    "upos_mask": cols[6],
                    "lemma": cols[7],
                    "old_counterpart": cols[8],
                    "old_meta": cols[9],
                }
            )
    if len(rows) != 150:
        raise RuntimeError(f"Expected 150 selection rows, got {len(rows)}")
    return rows


def load_mit_glosses() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with open(MIT_GLOSS_TSV, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.rstrip("\n")
            if not raw.strip() or raw.startswith("#"):
                continue
            cols = raw.split("\t")
            if cols[0] == "rank":
                continue
            if len(cols) != 8:
                raise ValueError(f"{MIT_GLOSS_TSV}:{line_no}: expected 8 cols, got {len(cols)}")
            rank, surface, variant, decided_upos, upos_mask, status, new_counterpart, reason = cols
            if status not in ("GLOSSED", "UNGLOSSED_DOUBT"):
                raise ValueError(f"{MIT_GLOSS_TSV}:{line_no}: invalid status {status!r}")
            if status == "GLOSSED":
                if not new_counterpart or new_counterpart == "-":
                    raise ValueError(f"{MIT_GLOSS_TSV}:{line_no}: GLOSSED row missing counterpart")
                for title in FORBIDDEN_GENDER_TITLES:
                    if title in new_counterpart:
                        raise ValueError(
                            f"{MIT_GLOSS_TSV}:{line_no}: forbidden gender title {title!r} in {new_counterpart!r}"
                        )
            else:
                if new_counterpart != "-":
                    raise ValueError(
                        f"{MIT_GLOSS_TSV}:{line_no}: UNGLOSSED_DOUBT must have new_counterpart=='-'"
                    )
            if not reason or reason == "-":
                raise ValueError(f"{MIT_GLOSS_TSV}:{line_no}: missing reason")
            rows.append(
                {
                    "rank": rank,
                    "surface": surface,
                    "variant": variant,
                    "decided_upos": decided_upos,
                    "upos_mask": upos_mask,
                    "status": status,
                    "new_counterpart": new_counterpart,
                    "reason": reason,
                }
            )
    if len(rows) != 150:
        raise RuntimeError(f"Expected 150 MIT gloss rows, got {len(rows)}")
    return rows


def apply_glosses() -> int:
    selection = load_selection()
    mit_rows = load_mit_glosses()

    for idx, (sel, mit) in enumerate(zip(selection, mit_rows), 1):
        expected_rank = str(idx)
        if sel["rank"] != expected_rank or mit["rank"] != expected_rank:
            raise ValueError(
                f"Rank mismatch at row {idx}: sel={sel['rank']!r}, mit={mit['rank']!r}"
            )
        sel_key = (sel["surface"], sel["variant"], sel["decided_upos"], sel["upos_mask"])
        mit_key = (mit["surface"], mit["variant"], mit["decided_upos"], mit["upos_mask"])
        if sel_key != mit_key:
            raise ValueError(f"Key mismatch at rank {idx}: {sel_key} != {mit_key}")

    header_lines: list[str] = []
    data_rows: list[tuple[int, list[str]]] = []
    with open(JA_TSV, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.rstrip("\n")
            if not raw.strip() or raw.startswith("#"):
                header_lines.append(raw)
                continue
            cols = raw.split("\t")
            if len(cols) != 8:
                raise ValueError(f"{JA_TSV}:{line_no}: expected 8 cols, got {len(cols)}")
            data_rows.append((line_no, cols))

    if len(data_rows) != 70827:
        raise RuntimeError(f"Expected 70827 data rows in {JA_TSV}, got {len(data_rows)}")

    by_key: dict[tuple[str, str, str, str], list[tuple[int, list[str]]]] = {}
    for line_no, cols in data_rows:
        key = (cols[0], cols[1], cols[3], cols[4])
        by_key.setdefault(key, []).append((line_no, cols))

    glossed_count = 0
    doubt_count = 0

    for sel, mit in zip(selection, mit_rows):
        key = (mit["surface"], mit["variant"], mit["decided_upos"], mit["upos_mask"])
        matches = [(ln, r) for ln, r in by_key.get(key, []) if r[6] == "-"]
        if len(matches) != 1:
            raise RuntimeError(
                f"Rank {mit['rank']} {key}: expected 1 unglossed match, got {len(matches)}"
            )
        line_no, row = matches[0]
        if str(line_no) != sel["ja_tsv_line"]:
            raise RuntimeError(
                f"Rank {mit['rank']} {key}: line_no {line_no} != selection {sel['ja_tsv_line']}"
            )
        if mit["status"] == "GLOSSED":
            row[6] = mit["new_counterpart"]
            row[7] = merge_meta(row[7], "src=first_party_mit")
            glossed_count += 1
        else:
            doubt_count += 1

    with open(JA_TSV, "w", encoding="utf-8", newline="\n") as out:
        for h in header_lines:
            out.write(h + "\n")
        for _ln, cols in data_rows:
            out.write("\t".join(cols) + "\n")

    print(
        f"Applied L1b batch: {glossed_count} GLOSSED, {doubt_count} UNGLOSSED_DOUBT "
        f"(total data rows={len(data_rows)})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--freeze-selection",
        action="store_true",
        help="Freeze top-150 katakana PROPN sem=person selection from C1 ja.tsv",
    )
    args = parser.parse_args()
    if args.freeze_selection:
        return freeze_selection()
    return apply_glosses()


if __name__ == "__main__":
    raise SystemExit(main())
