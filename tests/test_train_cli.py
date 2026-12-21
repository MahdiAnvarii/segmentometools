"""Tests of training, model folders and the command line (small synthetic data)."""

import json

import numpy as np
import pytest

from segmentometools import cli
from segmentometools.hmm import load_models, log_emissions, model_chromosomes, save_model
from segmentometools.train import train_chromosome


def synthetic_features(n=600, seed=0):
    """Window features from three alternating regimes (unmethylated, mixed, methylated)."""
    rng = np.random.default_rng(seed)
    regime = np.repeat(rng.integers(0, 3, n // 20 + 1), 20)[:n]
    meth = np.where(regime == 0, rng.beta(1, 30, n),
                    np.where(regime == 2, rng.beta(30, 1, n), rng.beta(5, 5, n)))
    meth[rng.random(n) < 0.1] = np.where(regime[rng.random(n) < 0.1] == 2, 1.0, 0.0)[:1]
    entropy = np.where(regime == 1, rng.gamma(6, 0.3, n), rng.gamma(4, 0.15, n))
    entropy[rng.random(n) < 0.2] = 0.0
    corr = np.where(regime == 1, rng.beta(5, 3, n), rng.beta(20, 1, n))
    corr[rng.random(n) < 0.2] = 1.0
    num_cpg = rng.poisson(2, n) + 2
    return np.column_stack([meth, entropy, corr, num_cpg.astype(float)])


def test_training_runs_and_sorts_states(tmp_path):
    X = synthetic_features()
    lines = []
    result = train_chromosome("chr21", X, max_iter=20, log=lines.append)
    hmm = result.hmm
    mean_meth = hmm.meth_p1 + (1 - hmm.meth_p0 - hmm.meth_p1) * hmm.meth_alpha / (
        hmm.meth_alpha + hmm.meth_beta)
    assert np.all(np.diff(mean_meth) > 0)                     # states ordered by methylation
    assert np.allclose(hmm.transition.sum(axis=1), 1)
    assert result.n_iterations == len(result.loglik_history) <= 20
    assert lines[0].startswith("Iter   1 loglik=")
    # MAP-EM can lower the plain log-likelihood; the log says so, as in the original
    decreased = np.diff(result.loglik_history) < -1e-8
    assert sum(line == 'Warning: likelihood decreased.' for line in lines) == decreased.sum()

    # saved model reloads with identical values and gives identical emissions
    save_model(tmp_path / "chr21.json", hmm)
    again = load_models(["chr21"], tmp_path)["chr21"]
    assert np.array_equal(log_emissions(again, X), log_emissions(hmm, X))
    assert model_chromosomes(tmp_path) == ["chr21"]


def test_training_is_reproducible():
    X = synthetic_features(seed=1)
    a = train_chromosome("chr1", X, max_iter=5, log=lambda line: None)
    b = train_chromosome("chr1", X, max_iter=5, log=lambda line: None)
    assert a.loglik_history == b.loglik_history
    assert np.array_equal(a.hmm.transition, b.hmm.transition)


def test_new_model_folder_naming(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parser = cli.build_parser()
    first = cli._new_model_dir(parser, None, "S")
    second = cli._new_model_dir(parser, None, "S")
    assert first.name == "S.segmentome_model" and second.name == "S.segmentome_model_2"
    (first / "chr1.json").write_text("{}")
    with pytest.raises(SystemExit):
        cli._new_model_dir(parser, str(first), "S")          # explicit -o must be new/empty


def test_command_line_checks(tmp_path, capsys):
    pat = tmp_path / "a.pat"
    pat.write_text("chr21\t1\tCC\t1\n")
    with pytest.raises(SystemExit):
        cli.main(["train", str(pat), str(pat)])               # train takes one PAT file
    assert "exactly one PAT file" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([str(pat), "--chroms", "chrX"])              # old form = segment
    assert "unknown chromosome" in capsys.readouterr().err
    model = tmp_path / "model"
    model.mkdir()
    (model / "chr21.json").write_text(json.dumps({}))
    with pytest.raises(SystemExit):
        cli.main(["segment", str(pat), "--model", str(model), "--chroms", "chr5"])
    assert "the model has no chr5" in capsys.readouterr().err
