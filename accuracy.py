#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from surfboard.gff3 import Transcript, parse_gff3

GFFCOMPARE = Path(__file__).resolve().with_name("gffcompare")
LEVELS = (
    ("base", "Base level"),
    ("exon", "Exon level"),
    ("intron", "Intron level"),
    ("intron-chain", "Intron chain level"),
    ("transcript", "Transcript level"),
    ("locus", "Locus level"),
)
ORDER = tuple(key for key, _ in LEVELS)


@dataclass(frozen=True, slots=True)
class Counts:
    tp: int | None
    fp: int | None
    fn: int | None
    reference: int | None
    prediction: int | None
    precision: float | None
    recall: float | None
    f1: float | None

    def as_dict(self) -> dict:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "reference": self.reference,
            "prediction": self.prediction,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


def read_gff3(path: str) -> tuple[list[Transcript], dict]:
    transcripts = parse_gff3(path)
    return transcripts, {
        "transcripts_scored": len(transcripts),
        "transcripts_with_CDS": sum(bool(t.spans["CDS"]) for t in transcripts),
        "unique_seqids": len({t.seqid for t in transcripts}),
    }


def write_gtf(transcripts: list[Transcript], path: Path) -> None:
    with path.open("w") as handle:
        for idx, transcript in enumerate(transcripts):
            if transcript.strand not in ("+", "-"):
                continue
            spans = transcript.spans.get("CDS") or transcript.spans.get("exon")
            if not spans:
                continue
            gid = transcript.gid.replace('"', "")
            for start, end in spans:
                handle.write(
                    f"{transcript.seqid}\t.\texon\t{start}\t{end}\t.\t"
                    f'{transcript.strand}\t.\tgene_id "{gid}"; transcript_id "t{idx}";\n'
                )


def _match_int(pattern: str, text: str) -> int | None:
    match = re.search(pattern, text)
    return int(match.group(1)) if match else None


def _match_pair(pattern: str, text: str) -> tuple[int, int] | None:
    match = re.search(pattern, text, re.DOTALL)
    return (int(match.group(1)), int(match.group(2))) if match else None


def _count_entry(
    tp: int | None,
    ref_n: int | None,
    pred_n: int | None,
) -> tuple[int | None, int | None, int | None, int | None, int | None]:
    if tp is None or ref_n is None or pred_n is None:
        return None, None, None, ref_n, pred_n
    return tp, max(0, pred_n - tp), max(0, ref_n - tp), ref_n, pred_n


def parse_stats(text: str) -> dict[str, Counts]:
    q_match = re.search(
        r"Query mRNAs\s*:\s*(\d+)\s+in\s+(\d+)\s+loci\s+\((\d+)\s+multi-exon", text
    )
    r_match = re.search(
        r"Reference mRNAs\s*:\s*(\d+)\s+in\s+(\d+)\s+loci\s+\((\d+)\s+multi-exon", text
    )
    q_mrna, q_loci, q_multi = map(int, q_match.groups()) if q_match else (0, 0, 0)
    r_mrna, r_loci, r_multi = map(int, r_match.groups()) if r_match else (0, 0, 0)
    ex_pair = _match_pair(r"Missed exons:\s*\d+/(\d+).*?Novel exons:\s*\d+/(\d+)", text)
    in_pair = _match_pair(
        r"Missed introns:\s*\d+/(\d+).*?Novel introns:\s*\d+/(\d+)", text
    )
    counts_by_key = {
        "base": (None, None, None, None, None),
        "exon": _count_entry(
            None,
            ex_pair[0] if ex_pair else None,
            ex_pair[1] if ex_pair else None,
        ),
        "intron": _count_entry(
            None,
            in_pair[0] if in_pair else None,
            in_pair[1] if in_pair else None,
        ),
        "intron-chain": _count_entry(
            _match_int(r"Matching intron chains:\s*(\d+)", text),
            r_multi if r_match else None,
            q_multi if q_match else None,
        ),
        "transcript": _count_entry(
            _match_int(r"Matching transcripts:\s*(\d+)", text),
            r_mrna if r_match else None,
            q_mrna if q_match else None,
        ),
        "locus": _count_entry(
            _match_int(r"Matching loci:\s*(\d+)", text),
            r_loci if r_match else None,
            q_loci if q_match else None,
        ),
    }
    result: dict[str, Counts] = {}
    for key, label in LEVELS:
        match = re.search(rf"{label}:\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|", text)
        if match:
            recall = float(match.group(1)) / 100.0
            precision = float(match.group(2)) / 100.0
            total = precision + recall
            f1 = 2 * precision * recall / total if total else 0.0
        else:
            recall, precision, f1 = None, None, None
        tp, fp, fn, ref_n, pred_n = counts_by_key[key]
        result[key] = Counts(tp, fp, fn, ref_n, pred_n, precision, recall, f1)
    return result


def calculate(ref: list[Transcript], pred: list[Transcript]) -> dict[str, Counts]:
    if not GFFCOMPARE.is_file():
        raise OSError(f"gffcompare binary not found: {GFFCOMPARE}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ref_path = tmp_dir / "ref.gtf"
        pred_path = tmp_dir / "query.gtf"
        out_prefix = tmp_dir / "out"
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_ref = pool.submit(write_gtf, ref, ref_path)
            f_pred = pool.submit(write_gtf, pred, pred_path)
            f_ref.result()
            f_pred.result()
        subprocess.run(
            [
                str(GFFCOMPARE),
                "-T",
                "--no-exon-merge",
                "--strict-match",
                "-r",
                str(ref_path),
                "-o",
                str(out_prefix),
                str(pred_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return parse_stats((tmp_dir / "out.stats").read_text())


def format_value(value: object, pct: bool) -> str:
    if value is None:
        return "NA"
    return f"{value:.2%}" if pct else str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--reference", required=True)
    parser.add_argument("-q", "--query", required=True)
    parser.add_argument("-s", "--seed")
    parser.add_argument("--protein-coding-only", action="store_true")
    parser.add_argument("--format", choices=("text", "tsv", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_ref = pool.submit(read_gff3, args.reference)
            f_pred = pool.submit(read_gff3, args.query)
            f_seed = pool.submit(read_gff3, args.seed) if args.seed else None
            ref, ref_meta = f_ref.result()
            pred, pred_meta = f_pred.result()
            seed = f_seed.result()[0] if f_seed is not None else None
        if args.protein_coding_only:
            ref = [t for t in ref if t.spans["CDS"]]
            pred = [t for t in pred if t.spans["CDS"]]
            if seed is not None:
                seed = [t for t in seed if t.spans["CDS"]]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_res = pool.submit(calculate, ref, pred)
            f_seed_res = pool.submit(calculate, ref, seed) if seed is not None else None
            result = f_res.result()
            seed_result = f_seed_res.result() if f_seed_res is not None else None
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.format == "json":
        print(
            json.dumps(
                {
                    "settings": {"protein_coding_only": args.protein_coding_only},
                    "reference": {**ref_meta, "transcripts_scored": len(ref)},
                    "query": {**pred_meta, "transcripts_scored": len(pred)},
                    "metrics": {k: result[k].as_dict() for k in ORDER},
                },
                indent=2,
            )
        )
    elif args.format == "tsv":
        keys = (
            "f1",
            "precision",
            "recall",
            "tp",
            "fp",
            "fn",
            "reference",
            "prediction",
        )
        print("\t".join(("metric", *keys)))
        for name in ORDER:
            d = result[name].as_dict()
            print(
                "\t".join(
                    (
                        name,
                        *(
                            "NA"
                            if d[k] is None
                            else f"{d[k]:.8f}"
                            if k in keys[:3]
                            else str(d[k])
                            for k in keys
                        ),
                    )
                )
            )
    else:
        rows: list[tuple[str, ...]] = [
            ("metric", "F1", "precision", "recall", "TP", "FP", "FN")
        ]
        for name in ORDER:
            d = result[name].as_dict()
            sd = seed_result[name].as_dict() if seed_result is not None else None
            rows.append(
                (
                    name,
                    *(
                        format_value(d[k], k in ("f1", "precision", "recall"))
                        + (
                            ""
                            if sd is None
                            else f" ({format_value(sd[k], k in ('f1', 'precision', 'recall'))})"
                        )
                        for k in ("f1", "precision", "recall", "tp", "fp", "fn")
                    ),
                )
            )
        widths = [max(map(len, column)) for column in zip(*rows)]
        for row in rows:
            print("  ".join(value.ljust(width) for value, width in zip(row, widths)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
