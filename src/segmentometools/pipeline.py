"""PAT file -> segmentome profile, and PAT file -> trained model folder."""

import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .features import window_features
from .hmm import decode, save_model
from .pat import read_pat
from .reference import GRID_START
from .segments import merge_windows, write_segments
from .train import (BETA_PRIOR, GAMMA_PRIOR, MAX_KAPPA, MIN_WINDOWS, SCALE_BOUNDS,
                    SHAPE_BOUNDS, TOL, TRANSITION_PRIOR, train_chromosome)

HEADER = "#chrom\tstart\tend\tstate\tsample\n"


def _say(msg, log=sys.stderr):
    if log:
        print(msg, file=log, flush=True)


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #
def segment_sample(pat_path, out_path, sample, reference, models, chroms,
                   model_label, not_in_model=(), log=sys.stderr):
    """Segment one PAT file and write its segmentome profile to ``out_path``.

    Returns the number of segments per chromosome.
    """
    summary = {}
    with open(out_path, "w") as out:
        out.write(f"#model: {model_label}\n")
        if not_in_model:
            out.write(f"#not segmented (no model): {', '.join(not_in_model)}\n")
        out.write(HEADER)
        for reads in read_pat(pat_path, chroms):
            t0 = time.time()
            chrom = reads.chrom
            windows, X = window_features(reads, reference[chrom], GRID_START[chrom])
            states = decode(models[chrom], X)
            segments = merge_windows(windows.start, windows.end, states)
            write_segments(out, chrom, *segments, sample)
            summary[chrom] = len(segments[0])
            _say(f"  {chrom:>5}: {len(windows):>9,} windows  {len(segments[0]):>8,} "
                 f"segments  ({time.time() - t0:.0f} s)", log)
    no_reads = [c for c in chroms if c not in summary]
    if no_reads and summary:
        _say(f"  no reads: {', '.join(no_reads)}", log)
    return summary


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def _train_job(chrom, X, max_iter, seed, echo=False):
    """Train one chromosome (runs in a worker process when --threads > 1)."""
    from threadpoolctl import threadpool_limits

    lines = []
    t0 = time.time()

    def log(line):
        lines.append(line)
        if echo:
            print(line, file=sys.stderr, flush=True)

    try:
        # One thread inside each job, so results do not depend on --threads.
        with threadpool_limits(1):
            result = train_chromosome(chrom, X, max_iter=max_iter, seed=seed, log=log)
        return chrom, result, lines, time.time() - t0, None
    except Exception as exc:  # reported, other chromosomes continue
        return chrom, None, lines, time.time() - t0, f"{type(exc).__name__}: {exc}"


def _versions():
    import numpy
    import scipy
    import sklearn
    return {"segmentometools": __version__, "python": platform.python_version(),
            "numpy": numpy.__version__, "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__}


def train_sample(pat_path, model_dir, sample, reference, chroms, max_iter, seed,
                 threads=1, verbose=False, log=sys.stderr):
    """Train the HMMs of ``chroms`` on one PAT file and write them to ``model_dir``."""
    model_dir = Path(model_dir)
    log_path = model_dir / "training_log.txt"
    started = datetime.now(timezone.utc)
    settings = {"max_iter": max_iter, "seed": seed, "tol_relative_loglik": TOL,
                "transition_prior_diagonal": TRANSITION_PRIOR, "beta_prior": BETA_PRIOR,
                "gamma_prior": GAMMA_PRIOR, "max_beta_concentration": MAX_KAPPA,
                "gamma_shape_bounds": list(SHAPE_BOUNDS),
                "gamma_scale_bounds": list(SCALE_BOUNDS), "min_windows": MIN_WINDOWS}

    with open(log_path, "w") as fh:
        fh.write(f"segmentometools {__version__} - training on {Path(pat_path).name}\n"
                 f"sample: {sample}\nstarted: {started:%Y-%m-%d %H:%M:%S} UTC\n"
                 f"settings: {json.dumps(settings)}\n")

    # Window features, one chromosome at a time
    _say("  computing window features ...", log)
    features = {}
    for reads in read_pat(pat_path, chroms):
        _, X = window_features(reads, reference[reads.chrom], GRID_START[reads.chrom])
        features[reads.chrom] = X

    report = {}
    jobs = []
    for chrom in chroms:
        if chrom not in features:
            report[chrom] = {"status": "skipped", "reason": "no reads"}
        elif features[chrom].shape[0] < MIN_WINDOWS:
            report[chrom] = {"status": "skipped", "windows": int(features[chrom].shape[0]),
                             "reason": f"fewer than {MIN_WINDOWS} windows"}
        else:
            jobs.append(chrom)
    for chrom, r in report.items():
        _say(f"  {chrom:>5}: skipped ({r['reason']})", log)

    def finish(chrom, result, lines, seconds, error):
        with open(log_path, "a") as fh:
            fh.write(f"\n{'=' * 70}\n{chrom}\n{'=' * 70}\n")
            fh.write("\n".join(lines) + "\n")
            if error:
                fh.write(f"FAILED: {error}\n")
        if verbose and threads > 1 and lines:
            _say(f"\n===== {chrom} =====\n" + "\n".join(lines), log)
        if error:
            report[chrom] = {"status": "failed", "reason": error}
            _say(f"  {chrom:>5}: failed ({error})", log)
            return
        training = {"trained_on": sample, "source_file": Path(pat_path).name,
                    "windows": result.n_windows, "n_iterations": result.n_iterations,
                    "converged": result.converged, "final_loglik": result.final_loglik,
                    "loglik_history": result.loglik_history, "settings": settings}
        save_model(model_dir / f"{chrom}.json", result.hmm, {"training": training})
        report[chrom] = {"status": "trained", "windows": result.n_windows,
                         "iterations": result.n_iterations, "converged": result.converged,
                         "final_loglik": result.final_loglik, "seconds": round(seconds)}
        state = "converged" if result.converged else "not converged"
        _say(f"  {chrom:>5}: {result.n_windows:>9,} windows  {result.n_iterations:>3} "
             f"iterations  {state}  ({seconds / 60:.1f} min)", log)

    if threads <= 1:
        for chrom in jobs:
            if verbose:
                _say(f"\n===== {chrom} =====", log)
            finish(*_train_job(chrom, features[chrom], max_iter, seed, echo=verbose))
    else:
        order = sorted(jobs, key=lambda c: -features[c].shape[0])   # largest first
        with ProcessPoolExecutor(max_workers=threads) as pool:
            futures = [pool.submit(_train_job, c, features[c], max_iter, seed) for c in order]
            for future in as_completed(futures):
                finish(*future.result())

    info = {"sample": sample, "source_file": Path(pat_path).name, "genome": "hg19",
            "created": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "settings": settings, "versions": _versions(),
            "chromosomes": {c: report[c] for c in chroms}}
    (model_dir / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
    return report
