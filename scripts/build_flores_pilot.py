#!/usr/bin/env python3
"""Build a deterministic FLORES-200 devtest pilot set for X -> English.

FLORES-200 is general news/travel/Wikijunior text, NOT social media. This pilot
exists to verify the harness and get a first quality signal; replace or augment
it with real posts/comments for the actual decision.

Usage:
    python scripts/build_flores_pilot.py \
        --flores-dir /path/to/flores200_dataset \
        --out data/flores_pilot.jsonl \
        --per-language 150
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# canonical language key -> FLORES-200 file prefix
DEFAULT_LANGS = {
    "sw": "swh_Latn",
    "ar": "arb_Arab",
    "tr": "tur_Latn",
}

# Optional dialects supported by FLORES-200 and the pilot config:
#   ar-EG=arz_Arab  (Egyptian Arabic)
#   ar-MA=ary_Arab  (Moroccan Arabic)


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def evenly_spaced_indices(total: int, count: int) -> list[int]:
    if count <= 0:
        raise ValueError("count must be positive")
    if count >= total:
        return list(range(total))
    if count == 1:
        return [total // 2]
    # Spread samples across the whole file so one article/topic does not dominate.
    return sorted({round(i * (total - 1) / (count - 1)) for i in range(count)})


def parse_lang_specs(specs: list[str] | None) -> dict[str, str]:
    if not specs:
        return dict(DEFAULT_LANGS)
    result: dict[str, str] = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"Expected CANONICAL=FLORES_CODE, got: {spec!r}")
        key, code = spec.split("=", 1)
        result[key.strip()] = code.strip()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flores-dir",
        required=True,
        help="Extracted flores200_dataset directory (contains devtest/ and metadata_devtest.tsv)",
    )
    parser.add_argument("--out", default="data/flores_pilot.jsonl")
    parser.add_argument("--per-language", type=int, default=150)
    parser.add_argument(
        "--languages",
        nargs="*",
        help="Override language map as CANONICAL=FLORES_CODE (e.g. sw=swh_Latn ar=arb_Arab)",
    )
    args = parser.parse_args()

    root = Path(args.flores_dir)
    devtest = root / "devtest"
    metadata_path = root / "metadata_devtest.tsv"
    if not devtest.is_dir() or not metadata_path.is_file():
        raise SystemExit(
            f"{root} does not look like flores200_dataset (need devtest/ and metadata_devtest.tsv)"
        )

    eng_lines = read_lines(devtest / "eng_Latn.devtest")
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = list(csv.DictReader(handle, delimiter="\t"))
    if len(metadata) != len(eng_lines):
        raise SystemExit(
            f"metadata rows ({len(metadata)}) != English lines ({len(eng_lines)})"
        )

    lang_map = parse_lang_specs(args.languages)
    records: list[dict] = []
    for canonical, flores_code in lang_map.items():
        source_path = devtest / f"{flores_code}.devtest"
        if not source_path.is_file():
            raise SystemExit(f"Missing FLORES devtest file: {source_path}")
        source_lines = read_lines(source_path)
        if len(source_lines) != len(eng_lines):
            raise SystemExit(
                f"{source_path.name}: {len(source_lines)} lines vs {len(eng_lines)} English lines"
            )
        for idx in evenly_spaced_indices(len(eng_lines), args.per_language):
            meta = metadata[idx]
            records.append(
                {
                    "id": f"flores_devtest_{canonical}_{idx + 1:04d}",
                    "source_lang": canonical,
                    "target_lang": "en",
                    "source_text": source_lines[idx].strip(),
                    "reference": eng_lines[idx].strip(),
                    "domain": "flores_wikinews",
                    "topic": meta.get("topic") or None,
                    "intent": None,
                    "metadata": {
                        "dataset": "FLORES-200",
                        "split": "devtest",
                        "flores_code": flores_code,
                        "flores_line": idx + 1,
                        "url": meta.get("URL"),
                        "has_image": meta.get("has_image"),
                        "has_hyperlink": meta.get("has_hyperlink"),
                    },
                }
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {out_path}")
    for canonical in lang_map:
        count = sum(1 for r in records if r["source_lang"] == canonical)
        print(f"  {canonical}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
