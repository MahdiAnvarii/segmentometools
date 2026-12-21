"""Command line.

    segmentometools segment sample.pat.gz [more.pat.gz ...] [--model DIR]
    segmentometools train sample.pat.gz [-o DIR]

``segmentometools sample.pat.gz`` (without a subcommand) means ``segment``.
"""

import argparse
import re
import sys
from pathlib import Path

from . import __version__
from .hmm import PUBLISHED, load_models, model_chromosomes
from .pipeline import segment_sample, train_sample
from .reference import AUTOSOMES, load_reference
from .train import MAX_ITER, SEED

OUTPUT_SUFFIX = ".segmentome.tsv"
MODEL_SUFFIX = ".segmentome_model"
COMMANDS = ("segment", "train")


def sample_name(pat_path):
    return re.sub(r"\.pat(\.gz)?$", "", Path(pat_path).name)


def _chroms(parser, text):
    if text is None:
        return None
    chroms = [c.strip() for c in text.split(",") if c.strip()]
    unknown = [c for c in chroms if c not in AUTOSOMES]
    if unknown or not chroms:
        parser.error(f"--chroms: unknown chromosome(s) {', '.join(unknown) or text!r} "
                     "(use chr1 ... chr22)")
    return [c for c in AUTOSOMES if c in chroms]


def _check_files(parser, paths):
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        parser.error(f"file not found: {', '.join(missing)}")


def _new_model_dir(parser, outdir, name):
    """Folder for a new model: -o as given (must be new or empty), else a numbered default."""
    if outdir:
        path = Path(outdir)
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            parser.error(f"{path} already exists and is not empty; choose a new folder")
        path.mkdir(parents=True, exist_ok=True)
        return path
    path, n = Path(f"{name}{MODEL_SUFFIX}"), 1
    while path.exists():
        n += 1
        path = Path(f"{name}{MODEL_SUFFIX}_{n}")
    path.mkdir()
    return path


# --------------------------------------------------------------------------- #
def _segment(parser, args):
    _check_files(parser, args.pat)
    if args.name and len(args.pat) > 1:
        parser.error("--name can only be used with a single PAT file")
    if args.model and not Path(args.model).is_dir():
        parser.error(f"model folder not found: {args.model}")

    available = model_chromosomes(args.model)
    if not available:
        parser.error(f"no chromosome models (chr*.json) in {args.model}")
    requested = _chroms(parser, args.chroms)
    if requested:
        missing = [c for c in requested if c not in available]
        if missing:
            parser.error(f"the model has no {', '.join(missing)}; "
                         f"it covers {', '.join(available)}")
        chroms, not_in_model = requested, []
    else:
        chroms = available
        not_in_model = [c for c in AUTOSOMES if c not in available]

    label = PUBLISHED if args.model is None else f"{args.model} (user-trained)"
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    reference = load_reference(chroms)
    models = load_models(chroms, args.model)
    if not_in_model:
        print(f"not in the model, not segmented: {', '.join(not_in_model)}", file=sys.stderr)
    for pat in args.pat:
        name = args.name or sample_name(pat)
        out = outdir / f"{name}{OUTPUT_SUFFIX}"
        print(name, file=sys.stderr, flush=True)
        summary = segment_sample(pat, out, name, reference, models, chroms, label,
                                 not_in_model)
        if not summary:
            print("  no reads on the selected chromosomes (is this an hg19 PAT file?)",
                  file=sys.stderr)
        print(f"  -> {out}  ({sum(summary.values()):,} segments)", file=sys.stderr)


def _train(parser, args):
    if len(args.pat) != 1:
        parser.error("train takes exactly one PAT file")
    _check_files(parser, args.pat)
    if args.max_iter < 1:
        parser.error("--max-iter must be at least 1")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    pat = args.pat[0]
    name = args.name or sample_name(pat)
    chroms = _chroms(parser, args.chroms) or list(AUTOSOMES)
    model_dir = _new_model_dir(parser, args.outdir, name)

    print(f"{name}: training {len(chroms)} chromosome model(s) -> {model_dir}",
          file=sys.stderr, flush=True)
    reference = load_reference(chroms)
    report = train_sample(pat, model_dir, name, reference, chroms, args.max_iter,
                          args.seed, args.threads, args.verbose)
    trained = [c for c, r in report.items() if r["status"] == "trained"]
    print(f"  -> {model_dir}  ({len(trained)} of {len(chroms)} chromosomes trained; "
          f"details in training_log.txt)", file=sys.stderr)
    if not trained:
        sys.exit(1)


# --------------------------------------------------------------------------- #
def build_parser():
    parser = argparse.ArgumentParser(
        prog="segmentometools",
        description="Segmentome profiles of WGBS samples (hg19, chr1-chr22): "
                    "unmethylated, transition and methylated segments.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="{segment,train}")

    seg = sub.add_parser(
        "segment", help="segment PAT file(s) (default command)",
        description="Segment one or more PAT files. Each X.pat.gz gives "
                    f"X{OUTPUT_SUFFIX} in the output folder.")
    seg.add_argument("pat", nargs="+", help="PAT file(s) from wgbstools (.pat or .pat.gz)")
    seg.add_argument("-o", "--outdir", default=".",
                     help="output folder (default: current folder)")
    seg.add_argument("-n", "--name", help="sample name (single input only; "
                                          "default: the PAT file name)")
    seg.add_argument("--model", help="model folder made by 'segmentometools train' "
                                     "(default: the published models)")
    seg.add_argument("--chroms", help="comma-separated chromosomes, e.g. chr21,chr22 "
                                      "(default: all chromosomes of the model)")
    seg.set_defaults(run=_segment, subparser=seg)

    tr = sub.add_parser(
        "train", help="train your own models on one PAT file",
        description="Train the chromosome HMMs on one PAT file with the procedure of "
                    "the published models. Creates a new model folder for "
                    "'segmentometools segment --model'.")
    tr.add_argument("pat", nargs="+", help="one PAT file from wgbstools (.pat or .pat.gz)")
    tr.add_argument("-o", "--outdir", help="new model folder "
                                           f"(default: <name>{MODEL_SUFFIX}, numbered if it exists)")
    tr.add_argument("-n", "--name", help="sample name (default: the PAT file name)")
    tr.add_argument("--chroms", help="comma-separated chromosomes (default: chr1-chr22)")
    tr.add_argument("--max-iter", type=int, default=MAX_ITER,
                    help=f"maximum EM iterations (default: {MAX_ITER})")
    tr.add_argument("--seed", type=int, default=SEED,
                    help=f"random seed of the k-means initialisation (default: {SEED})")
    tr.add_argument("--threads", type=int, default=1,
                    help="chromosomes trained in parallel (default: 1)")
    tr.add_argument("--verbose", action="store_true",
                    help="also print the per-iteration training log")
    tr.set_defaults(run=_train, subparser=tr)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in COMMANDS and argv[0] not in ("-h", "--help", "--version"):
        argv.insert(0, "segment")          # 'segmentometools sample.pat.gz' as in v1.0.0
    parser = build_parser()
    if not argv:
        parser.print_help()
        return
    args = parser.parse_args(argv)
    try:
        args.run(args.subparser, args)
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(f"segmentometools: error: {exc}")


if __name__ == "__main__":
    main()
