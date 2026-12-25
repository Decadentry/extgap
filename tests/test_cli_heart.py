import json

import numpy as np
import pandas as pd
import pytest

from extgap.cli import main
from extgap.heart import FEATURES, Imputer, load_centre


def run(capsys, args):
    code = main(args)
    out = capsys.readouterr()
    return code, out


def test_gap_cli(capsys):
    code, out = run(capsys, ["gap", "--internal", "56/70", "--external", "48/80"])
    assert code == 0
    assert json.loads(out.out)["abs_ci"][0] == pytest.approx(0.0524, abs=1e-4)


def test_bad_fraction_exits(capsys):
    with pytest.raises(SystemExit):
        main(["gap", "--internal", "90/80", "--external", "1/2"])


def test_auroc_plan_sim_cli(capsys):
    assert run(capsys, ["auroc", "--internal", "0.9", "--internal-pos", "50", "--internal-neg", "50", "--external", "0.8", "--external-pos", "50", "--external-neg", "50"])[0] == 0
    code, out = run(capsys, ["plan", "--p-int", "0.9", "--n-int", "50", "--p-ext", "0.85", "--halfwidth", "0.01"])
    assert code == 0 and json.loads(out.out)["n_ext"] is None
    code, out = run(capsys, ["simulate", "--studies", "200", "--k", "5"])
    assert code == 0 and json.loads(out.out)["n_total"] == 200
    code, out = run(capsys, ["simulate", "--studies", "10", "--rho", "1.5"])
    assert code == 2 and "rho" in out.err


def test_meta_cli(tmp_path, capsys):
    p = tmp_path / "g.csv"
    pd.DataFrame({"k_int": [90, 180, 45], "n_int": [100, 200, 50], "k_ext": [80, 170, 40], "n_ext": [100, 200, 50], "x": [2, 3, 1]}).to_csv(p, index=False)
    code, out = run(capsys, ["meta", str(p)])
    res = json.loads(out.out)
    assert code == 0 and res["random_effects"]["k"] == 3 and "meta_regression_on_x" in res
    q = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(q, index=False)
    assert run(capsys, ["meta", str(q)])[0] == 2
    assert run(capsys, ["meta", str(tmp_path / "missing.csv")])[0] == 2


def test_heart_loader_and_imputer(tmp_path):
    row = "63,1,4,140,0,0,1,112,1,3,2,?,?,2\n44,1,2,?,209,0,1,127,0,0,?,?,?,0\n"
    (tmp_path / "processed.va.data").write_text(row)
    df = load_centre("va", tmp_path)
    assert list(df.y) == [1, 0]
    assert np.isnan(df.chol.iloc[0])
    X = Imputer().fit(df).transform(df)
    assert X.shape[0] == 2 and not np.isnan(X).any()
    assert X.shape[1] == len(FEATURES) - 1 + 3 + len(Imputer.MISS)
    with pytest.raises(ValueError):
        load_centre("nowhere", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_centre("cleveland", tmp_path)


def test_cli_review_fixes(tmp_path, capsys):
    d = tmp_path / "dir.csv"
    d.mkdir()
    assert run(capsys, ["meta", str(d)])[0] == 2
    p = tmp_path / "c.csv"
    pd.DataFrame({"y": [0, 0, 0], "k_int": [90, 180, 45], "n_int": [100, 200, 50], "k_ext": [80, 170, 40], "n_ext": [100, 200, 50]}).to_csv(p, index=False)
    code, out = run(capsys, ["meta", str(p)])
    assert json.loads(out.out)["scale"] == "logit gap from counts"
    q = tmp_path / "two.csv"
    pd.DataFrame({"y": [0.1, 0.2], "v": [0.01, 0.02], "x": [1, 2]}).to_csv(q, index=False)
    code, out = run(capsys, ["meta", str(q)])
    assert code == 0 and json.loads(out.out)["meta_regression_on_x"].startswith("skipped")
    assert run(capsys, ["simulate", "--studies", "5", "--k", "100000"])[0] == 2
