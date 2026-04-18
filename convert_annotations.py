#!/usr/bin/env python3
"""
convert_annotations.py  (rev. 2 — actual SymbTr-txt format)

Reads the expert1/expert2/expert3 annotations from
MTG/otmm_symbolic_phrase_dataset v1.0 and emits:

    expert1.csv        one row per phrase: score, mbid, phrase#, start/end note
    expert2.csv        same
    expert3.csv        same
    file_manifest.csv  one row per score with per-expert coverage + counts
    alignment_spec.json  schema + inter-annotator alignment recipe

Input layout (unchanged across all three experts):
    <annotations_root>/
        expert{1,2,3}/<symbtr_name>.txt   full SymbTr-txt score with boundaries
        symbtr_mbid.csv                   score_name,mbid  (no header in v1.0)

Each .txt is a tab-separated SymbTr score with header:
    Sira  Kod  Nota53  NotaAE  Koma53  KomaAE  Pay  Payda  Ms  LNS  Bas  Soz1  Offset

Kod values used here:
    9, 10  real notes
    8      grace / ornament notes (still counted as notes)
    53     PHRASE BOUNDARY MARKER (what we extract)
    54     makam/usul change (captured in the modulations column)
    55     section/verse marker (noted but not a phrase boundary)

A boundary row (Kod==53) marks the END of a phrase. The phrase extends from
the note immediately after the previous boundary (or from the first note)
up to and including the last real note before this boundary row.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

EXPERT_DIRS = ("expert1", "expert2", "expert3")
NOTE_KODS = {8, 9, 10}
BOUNDARY_KOD = 53
MODULATION_KOD = 54

SYMBTR_NAME_RE = re.compile(
    r"^(?P<makam>[^-]+(?:-[^-]+)*?)--"
    r"(?P<form>[^-]+(?:-[^-]+)*?)--"
    r"(?P<usul>[^-]+(?:-[^-]+)*?)--"
    r"(?P<title>.*?)--"
    r"(?P<composer>.*)$"
)


def parse_symbtr_name(stem: str) -> dict:
    m = SYMBTR_NAME_RE.match(stem)
    if not m:
        return {"makam": "", "form": "", "usul": "", "title": stem, "composer": ""}
    return m.groupdict()


def parse_score_file(path: Path) -> list[dict]:
    """Return one row per phrase for the given expert's annotation of one score."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")  # handles BOM
    rows = text.splitlines()
    if not rows:
        return []

    header = rows[0].split("\t")
    # Locate Sıra column; tolerate either Turkish or ASCII spelling.
    idx_sira = 0
    for i, h in enumerate(header):
        if h.strip() in ("Sıra", "Sira"):
            idx_sira = i
            break
    idx_kod = 1
    for i, h in enumerate(header):
        if h.strip() == "Kod":
            idx_kod = i
            break
    idx_soz1 = -1
    for i, h in enumerate(header):
        if h.strip() == "Soz1":
            idx_soz1 = i
            break

    phrases: list[dict] = []
    first_note_sira: int | None = None
    last_note_sira: int | None = None
    pending_modulations: list[str] = []
    phrase_idx = 0
    note_count = 0

    for raw in rows[1:]:
        if not raw.strip():
            continue
        cells = raw.split("\t")
        if len(cells) <= max(idx_sira, idx_kod):
            continue
        try:
            # Format A uses int Sıra everywhere; Format B uses fractional Sıra
            # on Kod==53 rows to mean "between note N and note N+1".
            sira_f = float(cells[idx_sira])
            kod = int(cells[idx_kod])
        except ValueError:
            continue

        if kod in NOTE_KODS:
            sira_i = int(sira_f)  # note rows are always integer Sıra
            if first_note_sira is None:
                first_note_sira = sira_i
            last_note_sira = sira_i
            note_count += 1
        elif kod == BOUNDARY_KOD:
            if first_note_sira is not None and last_note_sira is not None:
                phrase_idx += 1
                phrases.append({
                    "phrase_index": phrase_idx,
                    "start_note_sira": first_note_sira,
                    "end_note_sira": last_note_sira,
                    # Preserve the raw marker value (may be fractional in Format B)
                    "boundary_marker_sira": (
                        int(sira_f) if sira_f.is_integer() else sira_f
                    ),
                    "n_notes": note_count,
                    "modulations": ";".join(pending_modulations),
                })
            first_note_sira = None
            last_note_sira = None
            pending_modulations = []
            note_count = 0
        elif kod == MODULATION_KOD:
            label = ""
            if 0 <= idx_soz1 < len(cells):
                label = cells[idx_soz1].strip()
            if label:
                pending_modulations.append(label)

    # Capture trailing notes not closed by a Kod==53 (rare) so nothing's dropped
    if first_note_sira is not None and last_note_sira is not None:
        phrase_idx += 1
        phrases.append({
            "phrase_index": phrase_idx,
            "start_note_sira": first_note_sira,
            "end_note_sira": last_note_sira,
            "boundary_marker_sira": last_note_sira,
            "n_notes": note_count,
            "modulations": ";".join(pending_modulations),
        })

    return phrases


def load_mbid_map(annotations_root: Path) -> dict[str, str]:
    """v1.0 symbtr_mbid.csv has NO header: each row is score_name,mbid."""
    mapping: dict[str, str] = {}
    for cand in (annotations_root / "symbtr_mbid.csv",
                 annotations_root.parent / "symbtr_mbid.csv"):
        if not cand.is_file():
            continue
        with cand.open(encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 2:
                    continue
                name, mbid = row[0].strip(), row[1].strip()
                if name.lower() in {"symbtr_name", "score_name", "name"}:
                    continue  # tolerate an accidental header row
                if name:
                    mapping[name] = mbid
        break
    return mapping


def collect(annotations_root: Path) -> tuple[dict, dict[str, str]]:
    scores: dict[str, dict] = defaultdict(lambda: {"fields": None, "experts": {}})
    for expert_num, sub in enumerate(EXPERT_DIRS, start=1):
        subdir = annotations_root / sub
        if not subdir.is_dir():
            print(f"[warn] missing folder: {subdir}", file=sys.stderr)
            continue
        for txt in sorted(subdir.glob("*.txt")):
            stem = txt.stem
            phrases = parse_score_file(txt)
            entry = scores[stem]
            if entry["fields"] is None:
                entry["fields"] = parse_symbtr_name(stem)
            entry["experts"][expert_num] = phrases
    return scores, load_mbid_map(annotations_root)


def write_expert_csv(scores, mbid_map, expert_num, out_path):
    rows_written = 0
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "score_name", "mbid", "phrase_index",
            "start_note_sira", "end_note_sira",
            "boundary_marker_sira", "n_notes", "modulations",
        ])
        for score_name in sorted(scores):
            phrases = scores[score_name]["experts"].get(expert_num)
            if not phrases:
                continue
            mbid = mbid_map.get(score_name, "")
            for p in phrases:
                w.writerow([
                    score_name, mbid, p["phrase_index"],
                    p["start_note_sira"], p["end_note_sira"],
                    p["boundary_marker_sira"], p["n_notes"], p["modulations"],
                ])
                rows_written += 1
    return rows_written


def write_manifest(scores, mbid_map, out_path):
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "score_name", "mbid",
            "makam", "form", "usul", "title", "composer",
            "has_expert1", "has_expert2", "has_expert3",
            "n_phrases_expert1", "n_phrases_expert2", "n_phrases_expert3",
            "n_experts_with_annotation",
        ])
        for score_name in sorted(scores):
            entry = scores[score_name]
            fields = entry["fields"] or {}
            experts = entry["experts"]
            has = {i: int(bool(experts.get(i))) for i in (1, 2, 3)}
            counts = {i: (len(experts[i]) if experts.get(i) else 0) for i in (1, 2, 3)}
            w.writerow([
                score_name, mbid_map.get(score_name, ""),
                fields.get("makam", ""), fields.get("form", ""),
                fields.get("usul", ""), fields.get("title", ""),
                fields.get("composer", ""),
                has[1], has[2], has[3],
                counts[1], counts[2], counts[3],
                sum(has.values()),
            ])
    return len(scores)


def write_alignment_spec(scores, out_path):
    totals = {
        i: sum(len(e["experts"].get(i, [])) for e in scores.values())
        for i in (1, 2, 3)
    }
    spec = {
        "dataset": "otmm_symbolic_phrase_dataset v1.0 (Karaosmanoglu et al., FMA 2014)",
        "source_file_format": "SymbTr-txt (tab-separated), one file per score per expert",
        "reference": (
            "Karaosmanoglu, M. K., Bozkurt, B., Holzapfel, A., & Disiacik, N. D. "
            "(2014). A symbolic dataset of Turkish makam music phrases. "
            "Folk Music Analysis Workshop (FMA), Istanbul."
        ),
        "extraction": {
            "note_rows": "Kod in {8, 9, 10}",
            "phrase_boundary_rows": "Kod == 53",
            "modulation_rows": "Kod == 54 (label read from Soz1 column)",
            "convention": (
                "A Kod==53 row ends the phrase. The phrase spans notes since "
                "the previous Kod==53 (or file start), up to and including the "
                "last note row before this boundary."
            ),
        },
        "schema": {
            "expertN.csv": [
                {"name": "score_name", "type": "string",
                 "description": "SymbTr stem: makam--form--usul--title--composer"},
                {"name": "mbid", "type": "string",
                 "description": "MusicBrainz ID from symbtr_mbid.csv; blank if unmapped"},
                {"name": "phrase_index", "type": "integer",
                 "description": "1-based position of the phrase within this score"},
                {"name": "start_note_sira", "type": "integer",
                 "description": "Sıra of the first note of the phrase"},
                {"name": "end_note_sira", "type": "integer",
                 "description": "Sıra of the last note of the phrase"},
                {"name": "boundary_marker_sira", "type": "integer",
                 "description": "Sıra of the Kod==53 row that closed this phrase; "
                                "equals end_note_sira when no closing marker is present"},
                {"name": "n_notes", "type": "integer",
                 "description": "Count of note rows (Kod in {8,9,10}) in the phrase"},
                {"name": "modulations", "type": "string",
                 "description": "Semicolon-separated Kod==54 labels that occurred "
                                "inside this phrase (e.g. 'hicaz@la4')"},
            ],
            "file_manifest.csv_key": "score_name",
        },
        "alignment": {
            "join_key": "score_name",
            "within_score_alignment": "end_note_sira (the conventional phrase endpoint)",
            "procedures": {
                "strict_agreement": (
                    "Inner-join experts on (score_name, end_note_sira). "
                    "Matching rows / each expert's rows = precision and recall."
                ),
                "tolerant_agreement": (
                    "For expert A's boundary at b, match expert B's boundary b' "
                    "if |b - b'| <= w, w ∈ {1,2,3}. Compute per-score F1 then "
                    "mean across scores."
                ),
                "per_note_binary": (
                    "Build a binary vector over Sıra for each expert "
                    "(1 = boundary endpoint, 0 otherwise), then Cohen's kappa "
                    "(pairwise) or Fleiss' kappa (three experts) on the shared "
                    "scores."
                ),
            },
            "recommended_shared_subset": (
                "Filter file_manifest.csv to n_experts_with_annotation == 3 "
                "before computing any three-way agreement metric."
            ),
        },
        "coverage": {
            "n_scores_seen": len(scores),
            "total_phrases": {f"expert{i}": totals[i] for i in (1, 2, 3)},
            "grand_total_phrases": sum(totals.values()),
            "scores_with_all_three_experts": sum(
                1 for e in scores.values() if len(e["experts"]) == 3
            ),
            "scores_with_only_expert1": sum(
                1 for e in scores.values() if list(e["experts"].keys()) == [1]
            ),
        },
        "notes": [
            "All Sıra values index rows within each expert's own SymbTr-txt file "
            "for that score. Sıra numbering is consistent across experts for the "
            "same score (the underlying score is identical; only Kod==53 marker "
            "placements differ), so joining on Sıra across experts is meaningful.",
            "Paper-era totals (31,362 phrases across 480 scores) differ slightly "
            "from v1.0 release totals because UTF-8 reencoding and duplicate "
            "removal changed the file set between the original and v1.0.",
        ],
    }
    out_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False),
                        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("annotations_root")
    ap.add_argument("output_dir")
    args = ap.parse_args()

    ann_root = Path(args.annotations_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ann_root.is_dir():
        print(f"ERROR: {ann_root} is not a directory", file=sys.stderr)
        return 2

    scores, mbid_map = collect(ann_root)
    if not scores:
        print("ERROR: no annotation files found", file=sys.stderr)
        return 3

    summary = {}
    for i in (1, 2, 3):
        summary[f"expert{i}.csv"] = write_expert_csv(
            scores, mbid_map, i, out_dir / f"expert{i}.csv"
        )
    summary["file_manifest.csv"] = write_manifest(
        scores, mbid_map, out_dir / "file_manifest.csv"
    )
    write_alignment_spec(scores, out_dir / "alignment_spec.json")
    summary["alignment_spec.json"] = "ok"

    print("Wrote:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print(f"\nOutput directory: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
