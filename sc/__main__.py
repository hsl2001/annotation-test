from __future__ import annotations

import argparse
import zlib
from collections import defaultdict

from accuracy import main as accuracy_main
from sc.critic import SpliceCritic, role_models
from sc.cwt_features import PERIODS, W0, CwtFeatureBank, read_fasta
from sc.gff3 import parse_gff3, write_gff3
from sc.polish import polish_all
from sc.student import fit, length_model, views


def run(args: argparse.Namespace) -> None:
    records = read_fasta(args.fasta)
    by_seqid = defaultdict(list)
    for transcript in parse_gff3(args.seed_gff3):
        by_seqid[transcript.seqid].append(transcript)
    parameters = fit(by_seqid, records)
    banks = {
        seqid: CwtFeatureBank(codes, PERIODS, W0) for seqid, codes in records.items()
    }
    record_views = {seqid: views(codes) for seqid, codes in records.items()}
    models = role_models(by_seqid, banks, record_views)
    polished = []
    for seqid, codes in records.items():
        transcripts = by_seqid.get(seqid, [])
        critic = SpliceCritic(banks[seqid], len(codes), models)
        polished.extend(
            polish_all(
                seqid,
                codes,
                transcripts,
                parameters,
                critic,
                length_model(transcripts),
            )
        )
    polished.sort(key=lambda t: (t.seqid, t.spans["exon"][0][0]))
    write_gff3(args.output, polished)
    if args.target:
        accuracy_main(["-r", args.target, "-q", args.output])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--seed-gff3", required=True)
    parser.add_argument("--target")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, EOFError, zlib.error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
