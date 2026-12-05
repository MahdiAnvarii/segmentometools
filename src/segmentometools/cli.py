"""Command line: segmentometools sample.pat.gz [more.pat.gz ...]"""

import argparse
import re
import sys
from pathlib import Path

from . import __version__
from .hmm import load_models
from .pipeline import segment_sample
from .reference import AUTOSOMES, load_reference

OUTPUT_SUFFIX = ".segmentome.tsv"


def sample_name(pat_path):
    return re.sub(r"\.pat(\.gz)?$", "", Path(pat_path).name)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="segmentometools",
        description="Compute the segmentome profile of WGBS samples: their "
                    "unmethylated, transition and methylated segments (hg19, chr1-chr22).",
        epilog="Each input X.pat.gz gives X" + OUTPUT_SUFFIX + " in the output folder.")
    parser.add_argument("pat", nargs="+", help="PAT file(s) from wgbstools (.pat or .pat.gz)")
    parser.add_argument("-o", "--outdir", default=".",
                        help="output folder (default: current folder)")
    parser.add_argument("-n", "--name",
                        help="sample name for the output (one input only; "
                             "default: the PAT file name)")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = parser.parse_args(argv)

    if args.name and len(args.pat) > 1:
        parser.error("--name can only be used with a single PAT file")
    missing = [p for p in args.pat if not Path(p).is_file()]
    if missing:
        parser.error(f"file not found: {', '.join(missing)}")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    try:
        reference = load_reference(AUTOSOMES)
        models = load_models(AUTOSOMES)
        for pat in args.pat:
            name = args.name or sample_name(pat)
            out = outdir / f"{name}{OUTPUT_SUFFIX}"
            print(f"{name}", file=sys.stderr, flush=True)
            summary = segment_sample(pat, out, name, reference, models)
            if not summary:
                print("  no reads on chr1-chr22 (is this an hg19 PAT file?)", file=sys.stderr)
            print(f"  -> {out}  ({sum(summary.values()):,} segments)", file=sys.stderr)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"segmentometools: error: {exc}")


if __name__ == "__main__":
    main()
