"""Loader for the four-centre UCI Heart Disease data (Janosi, Steinbrunn, Pfisterer, Detrano 1989).

Source: UCI Machine Learning Repository, doi:10.24432/C52P4X, licence CC BY 4.0. The data are
downloaded by ``scripts/download_heart.py`` and never redistributed with this package.

Centres: Cleveland Clinic (303), Hungarian Institute of Cardiology (294), University Hospitals
Zurich and Basel (pooled as "switzerland", 123) and VA Long Beach (200). Outcome: angiographic
disease (num > 0). Features: the 10 variables recorded at all four centres; slope, ca and thal
are mostly missing outside Cleveland and are not used. Cholesterol 0 and resting blood pressure 0
(physiologically impossible) are coded as missing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["COLUMNS", "FEATURES", "CENTRES", "load_centre", "load_all", "Imputer"]

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak"]
CENTRES = {"cleveland": "processed.cleveland.data", "hungarian": "processed.hungarian.data", "switzerland": "processed.switzerland.data", "va": "processed.va.data"}


def load_centre(name: str, data_dir: str | Path = "data/heart") -> pd.DataFrame:
    """One centre as a DataFrame with FEATURES, ``y`` (0/1) and ``centre``."""
    if name not in CENTRES:
        raise ValueError(f"unknown centre {name!r}; choose from {sorted(CENTRES)}")
    path = Path(data_dir) / CENTRES[name]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/download_heart.py first")
    df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    df["chol"] = df["chol"].replace(0, np.nan)
    df["trestbps"] = df["trestbps"].replace(0, np.nan)
    df = df[df["num"].notna()].copy()
    df["y"] = (df["num"] > 0).astype(int)
    df["centre"] = name
    return df[FEATURES + ["y", "centre"]].reset_index(drop=True)


def load_all(data_dir: str | Path = "data/heart") -> pd.DataFrame:
    return pd.concat([load_centre(c, data_dir) for c in CENTRES], ignore_index=True)


class Imputer:
    """Median imputation fitted on training data, chest-pain one-hot, missing indicators for the seven variables in ``MISS``."""

    MISS = ["trestbps", "chol", "fbs", "thalach", "oldpeak", "exang", "restecg"]

    def fit(self, df: pd.DataFrame) -> Imputer:
        self.med_ = df[FEATURES].median(numeric_only=True)
        if self.med_.isna().any():
            # a feature entirely missing in the training data: fall back to 0
            self.med_ = self.med_.fillna(0.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES].copy()
        miss = X[self.MISS].isna().astype(float).add_suffix("_missing")
        X = X.fillna(self.med_)
        cp = pd.get_dummies(X.pop("cp").round().clip(1, 4).astype(int), prefix="cp").reindex(columns=[f"cp_{i}" for i in (2, 3, 4)], fill_value=0)
        return np.column_stack([X.to_numpy(float), cp.to_numpy(float), miss.to_numpy(float)])
