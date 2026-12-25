"""E3-E6 on the four-centre UCI Heart Disease data (CC BY 4.0, doi:10.24432/C52P4X).

E3  Train at Cleveland; internal hold-out vs three external centres (AUROC, accuracy, calibration).
E4  All train/test centre pairs; random-effects pooling of logit-AUROC gaps.
E5  Gap vs training-set size (learning curve), repeated splits.
E6  Test-set model selection on real data: pick the best of 20 configurations on a small
    internal test set and compare its internal and external AUROC.

Run scripts/download_heart.py first. Writes results/heart.json and docs/figures/heart_*.png.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from extgap.gaps import auroc_gap, bootstrap_gap
from extgap.heart import CENTRES, Imputer, load_centre
from extgap.meta import random_effects

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIG = ROOT / "docs" / "figures"
SEED = 2026
warnings.filterwarnings("ignore")


def lr(c: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))


def rf(depth=None, leaf: int = 1, seed: int = 0):
    return RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=leaf, random_state=seed, n_jobs=2)


def fit_predict(model, tr, tests):
    imp = Imputer().fit(tr)
    model.fit(imp.transform(tr), tr.y.to_numpy())
    return [model.predict_proba(imp.transform(t))[:, 1] for t in tests]


def cal_in_large(y, p) -> float:
    """Observed minus mean predicted risk."""
    return float(np.mean(y) - np.mean(p))


def split(df, frac, rng):
    idx = rng.permutation(len(df))
    k = int(round(frac * len(df)))
    return df.iloc[idx[k:]], df.iloc[idx[:k]]


def stratified_split(df, n_test, rng):
    pos = np.flatnonzero(df.y.to_numpy() == 1)
    neg = np.flatnonzero(df.y.to_numpy() == 0)
    k1 = int(round(n_test * len(pos) / len(df)))
    te = np.concatenate([rng.choice(pos, k1, replace=False), rng.choice(neg, n_test - k1, replace=False)])
    mask = np.zeros(len(df), bool)
    mask[te] = True
    return df[~mask], df[mask]


def main() -> None:
    t0 = time.time()
    data = {c: load_centre(c, ROOT / "data" / "heart") for c in CENTRES}
    res: dict = {"centres": {c: {"n": int(len(d)), "prevalence": round(float(d.y.mean()), 3),
                                 "missing_chol": round(float(d.chol.isna().mean()), 3)} for c, d in data.items()}}
    ext_names = ["hungarian", "va", "switzerland"]

    # ---- E3: fixed split at Cleveland, bootstrap CIs
    rng = np.random.default_rng(SEED)
    tr, te = stratified_split(data["cleveland"], 91, rng)
    e3 = {}
    for mname, model in (("logistic", lr()), ("random_forest", rf(seed=SEED))):
        preds = fit_predict(model, tr, [te] + [data[e] for e in ext_names])
        row = {"internal": {"auroc": roc_auc_score(te.y, preds[0]), "accuracy": accuracy_score(te.y, preds[0] > 0.5),
                            "cal_in_large": cal_in_large(te.y, preds[0]), "n": int(len(te))}}
        for e, p in zip(ext_names, preds[1:], strict=True):
            y = data[e].y.to_numpy()
            g = bootstrap_gap(roc_auc_score, te.y.to_numpy(), preds[0], y, p, n_boot=2000, seed=SEED, name="auroc")
            ga = bootstrap_gap(lambda a, b: accuracy_score(a, b > 0.5), te.y.to_numpy(), preds[0], y, p, n_boot=2000, seed=SEED, name="accuracy")
            row[e] = {"auroc": g.external, "auroc_gap": g.abs_gap, "auroc_gap_ci": g.abs_ci, "auroc_rel_drop_pct": 100 * g.rel_drop,
                      "accuracy": ga.external, "accuracy_gap": ga.abs_gap, "accuracy_gap_ci": ga.abs_ci,
                      "cal_in_large": cal_in_large(y, p), "n": int(len(y))}
        e3[mname] = row
    res["E3_cleveland_fixed_split"] = e3
    print("E3 done", round(time.time() - t0), flush=True)

    # ---- E4: all pairs (train 70% of A, internal 30% of A, external = each other centre); logistic
    pairs = []
    for a in ["cleveland", "hungarian", "va"]:
        aucs_int, rows = [], []
        for r in range(50):
            rr = np.random.default_rng(SEED + r)
            tr, te = stratified_split(data[a], int(round(0.3 * len(data[a]))), rr)
            others = [b for b in CENTRES if b != a]
            preds = fit_predict(lr(), tr, [te] + [data[b] for b in others])
            aucs_int.append(roc_auc_score(te.y, preds[0]))
            rows.append({b: roc_auc_score(data[b].y, p) for b, p in zip(others, preds[1:], strict=True)})
        ai = float(np.mean(aucs_int))
        te_pos = int(round(0.3 * len(data[a]) * data[a].y.mean()))
        te_neg = int(round(0.3 * len(data[a]))) - te_pos
        for b in [x for x in CENTRES if x != a]:
            ae = float(np.mean([row[b] for row in rows]))
            npos, nneg = int(data[b].y.sum()), int((1 - data[b].y).sum())
            g = auroc_gap(ai, te_pos, te_neg, ae, npos, nneg)
            pairs.append({"train": a, "test": b, "auroc_internal_mean50": ai, "auroc_external_mean50": ae, "gap": ai - ae,
                          "logit_gap": g.logit_gap, "logit_se_single_split": g.logit_se})
    y = [p["logit_gap"] for p in pairs]
    v = [p["logit_se_single_split"] ** 2 for p in pairs]
    res["E4_pairs"] = {"pairs": pairs, "pooled_logit_gap_REML_HKSJ": random_effects(y, v).to_dict(),
                       "note": "pairs share training and test centres, so they are not independent; pooling is illustrative"}
    print("E4 done", round(time.time() - t0), flush=True)

    # ---- E5: learning curve at Cleveland; external = unweighted mean of the Hungarian and VA AUROCs
    ext = [data["hungarian"], data["va"]]
    curve = []
    for n_train in (30, 60, 100, 150, 212):
        gi, ge = [], []
        for r in range(200):
            rr = np.random.default_rng(10_000 + r)
            pool, te = stratified_split(data["cleveland"], 91, rr)
            tr = pool.iloc[rr.permutation(len(pool))[:n_train]]
            if tr.y.nunique() < 2:
                continue
            preds = fit_predict(lr(), tr, [te] + ext)
            gi.append(roc_auc_score(te.y, preds[0]))
            ge.append(np.mean([roc_auc_score(e.y, p) for e, p in zip(ext, preds[1:], strict=True)]))
        gi, ge = np.array(gi), np.array(ge)
        curve.append({"n_train": n_train, "reps": int(len(gi)), "auroc_internal_mean": float(gi.mean()), "auroc_external_mean": float(ge.mean()),
                      "gap_mean": float((gi - ge).mean()), "gap_sd": float((gi - ge).std(ddof=1)),
                      "rel_drop_pct_median": float(100 * np.median(1 - ge / gi)), "share_gap_positive": float(np.mean(gi > ge))})
        print("E5", n_train, curve[-1]["gap_mean"], flush=True)
    res["E5_learning_curve"] = curve

    # ---- E6: test-set model selection among 20 configurations
    rf_grid = [("rf", (d, leaf)) for d in (2, 4, 8, None) for leaf in (1, 5, 15) if not (d == 2 and leaf == 15)][:10]
    configs = [("lr", c) for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30)] + rf_grid
    sel = []
    for n_test in (30, 91):
        out = []
        for r in range(100):
            rr = np.random.default_rng(20_000 + r)
            tr, te = stratified_split(data["cleveland"], n_test, rr)
            ai, ae = [], []
            for kind, par in configs:
                m = lr(par) if kind == "lr" else rf(depth=par[0], leaf=par[1], seed=r)
                preds = fit_predict(m, tr, [te] + ext)
                ai.append(roc_auc_score(te.y, preds[0]))
                ae.append(np.mean([roc_auc_score(e.y, p) for e, p in zip(ext, preds[1:], strict=True)]))
            ai, ae = np.array(ai), np.array(ae)
            j = int(np.argmax(ai))
            out.append((ai[j], ae[j], ai.mean(), ae.mean(), ae.max()))
        o = np.array(out)
        sel.append({"n_test": n_test, "reps": 100, "k_configs": len(configs),
                    "selected_internal": float(o[:, 0].mean()), "selected_external": float(o[:, 1].mean()),
                    "selected_gap": float((o[:, 0] - o[:, 1]).mean()),
                    "average_config_internal": float(o[:, 2].mean()), "average_config_external": float(o[:, 3].mean()),
                    "average_config_gap": float((o[:, 2] - o[:, 3]).mean()),
                    "optimism_of_selected_internal": float((o[:, 0] - o[:, 2]).mean()),
                    "best_possible_external": float(o[:, 4].mean())})
        print("E6", sel[-1], flush=True)
    res["E6_test_set_selection"] = sel
    res["runtime_s"] = round(time.time() - t0, 1)
    OUT.mkdir(exist_ok=True)
    (OUT / "heart.json").write_text(json.dumps(res, indent=2, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    n = [c["n_train"] for c in curve]
    ax.plot(n, [c["auroc_internal_mean"] for c in curve], "o-", label="internal (Cleveland hold-out, n=91)")
    ax.plot(n, [c["auroc_external_mean"] for c in curve], "s-", label="external (Hungary, VA)")
    ax.set_xlabel("training patients (Cleveland)")
    ax.set_ylabel("mean AUROC (200 splits)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "heart_learning_curve.png", dpi=200)
    print(f"done in {res['runtime_s']} s")


if __name__ == "__main__":
    main()
