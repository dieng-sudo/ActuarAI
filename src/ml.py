# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _rmse(y, yhat) -> float:
    return float(np.sqrt(mean_squared_error(y, yhat)))


def _ensure_dir_for_file(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


# ----------------------------------------------------------
# LIFE — PRICING (single + annual)
# ----------------------------------------------------------
def train_models_pricing(
    data_path: str = "data/dataset_pricing.csv",
    out_dir: str = "models",
    report_path: str = "outputs/model_scores_pricing.csv",
    test_size: float = 0.2,
    seed: int = 42,
):
    """
    Entraîne 2 modèles (ridge + HGB) sur les cibles actuarielles :
      - single_premium_act
      - annual_premium_act

    Sauvegarde les modèles:
      - ridge_single_premium_act.joblib / hgb_single_premium_act.joblib
      - ridge_annual_premium_act.joblib / hgb_annual_premium_act.joblib
    """
    os.makedirs(out_dir, exist_ok=True)
    _ensure_dir_for_file(report_path)

    df = pd.read_csv(data_path)

    feats = ["x", "m", "m_prime", "n", "i", "A", "birth_year"]
    targets = ["single_premium_act", "annual_premium_act"]

    # garde-fou si un CSV différent est fourni
    missing = [c for c in feats + targets if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes manquantes dans {data_path}: {missing}")

    X = df[feats].copy()

    rows = []
    for target in targets:
        y = df[target].copy()

        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=seed, shuffle=True
        )

        # Ridge
        m_ridge = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ])
        m_ridge.fit(Xtr, ytr)
        pred = m_ridge.predict(Xte)

        rows.append({
            "model_name": "ridge",
            "target": target,
            "mae": float(mean_absolute_error(yte, pred)),
            "rmse": _rmse(yte, pred),
            "r2": float(r2_score(yte, pred)),
            "n_train": int(len(Xtr)),
            "n_test": int(len(Xte)),
        })
        joblib.dump(m_ridge, os.path.join(out_dir, f"ridge_{target}.joblib"))

        # HGB
        m_hgb = HistGradientBoostingRegressor(random_state=seed)
        m_hgb.fit(Xtr, ytr)
        pred2 = m_hgb.predict(Xte)

        rows.append({
            "model_name": "hgb",
            "target": target,
            "mae": float(mean_absolute_error(yte, pred2)),
            "rmse": _rmse(yte, pred2),
            "r2": float(r2_score(yte, pred2)),
            "n_train": int(len(Xtr)),
            "n_test": int(len(Xte)),
        })
        joblib.dump(m_hgb, os.path.join(out_dir, f"hgb_{target}.joblib"))

    rep = pd.DataFrame(rows)
    rep.to_csv(report_path, index=False)
    return rep


# ----------------------------------------------------------
# LIFE — RESERVES (V_t)
# ----------------------------------------------------------
def train_models_reserves(
    data_path: str = "data/dataset_reserves.csv",
    out_dir: str = "models",
    report_path: str = "outputs/model_scores_reserves.csv",
    test_size: float = 0.2,
    seed: int = 42,
):
    """
    Entraîne 2 modèles (ridge + HGB) sur la réserve actuarielle :
      - reserve_act

    Sauvegarde les modèles:
      - ridge_reserve_act.joblib / hgb_reserve_act.joblib
    """
    os.makedirs(out_dir, exist_ok=True)
    _ensure_dir_for_file(report_path)

    df = pd.read_csv(data_path)

    feats = ["x", "m", "m_prime", "n", "i", "A", "birth_year", "t"]
    target = "reserve_act"

    missing = [c for c in feats + [target] if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes manquantes dans {data_path}: {missing}")

    X = df[feats].copy()
    y = df[target].copy()

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=seed, shuffle=True
    )

    rows = []

    # Ridge
    m_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    m_ridge.fit(Xtr, ytr)
    pred = m_ridge.predict(Xte)

    rows.append({
        "model_name": "ridge",
        "target": target,
        "mae": float(mean_absolute_error(yte, pred)),
        "rmse": _rmse(yte, pred),
        "r2": float(r2_score(yte, pred)),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
    })
    joblib.dump(m_ridge, os.path.join(out_dir, f"ridge_{target}.joblib"))

    # HGB
    m_hgb = HistGradientBoostingRegressor(random_state=seed)
    m_hgb.fit(Xtr, ytr)
    pred2 = m_hgb.predict(Xte)

    rows.append({
        "model_name": "hgb",
        "target": target,
        "mae": float(mean_absolute_error(yte, pred2)),
        "rmse": _rmse(yte, pred2),
        "r2": float(r2_score(yte, pred2)),
        "n_train": int(len(Xtr)),
        "n_test": int(len(Xte)),
    })
    joblib.dump(m_hgb, os.path.join(out_dir, f"hgb_{target}.joblib"))

    rep = pd.DataFrame(rows)
    rep.to_csv(report_path, index=False)
    return rep


# ----------------------------------------------------------
# NON-LIFE (frequency × severity)
# ----------------------------------------------------------
def train_models_nonlife(
    data_path: str = "data/dataset_nonlife.csv",
    out_dir: str = "models",
    report_path: str = "outputs/model_scores_nonlife.csv",
    test_size: float = 0.2,
    seed: int = 42,
):
    """
    Entraîne 2 modèles (ridge + HGB) pour NON-LIFE sur:
      - pure_premium
      - loaded_premium
      - agg_loss
    """
    os.makedirs(out_dir, exist_ok=True)
    _ensure_dir_for_file(report_path)

    df = pd.read_csv(data_path)

    feats = ["exposure", "loading", "age", "region", "bonus", "vehicle_value"]
    targets = ["pure_premium", "loaded_premium", "agg_loss"]

    missing = [c for c in feats + targets if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes manquantes dans {data_path}: {missing}")

    X = df[feats].copy()
    rows = []

    for target in targets:
        y = df[target].copy()
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, random_state=seed, shuffle=True
        )

        # Ridge
        m_ridge = Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ])
        m_ridge.fit(Xtr, ytr)
        pred = m_ridge.predict(Xte)

        rows.append({
            "model_name": "ridge",
            "target": target,
            "mae": float(mean_absolute_error(yte, pred)),
            "rmse": _rmse(yte, pred),
            "r2": float(r2_score(yte, pred)),
            "n_train": int(len(Xtr)),
            "n_test": int(len(Xte)),
        })
        joblib.dump(m_ridge, os.path.join(out_dir, f"ridge_nonlife_{target}.joblib"))

        # HGB
        m_hgb = HistGradientBoostingRegressor(random_state=seed)
        m_hgb.fit(Xtr, ytr)
        pred2 = m_hgb.predict(Xte)

        rows.append({
            "model_name": "hgb",
            "target": target,
            "mae": float(mean_absolute_error(yte, pred2)),
            "rmse": _rmse(yte, pred2),
            "r2": float(r2_score(yte, pred2)),
            "n_train": int(len(Xtr)),
            "n_test": int(len(Xte)),
        })
        joblib.dump(m_hgb, os.path.join(out_dir, f"hgb_nonlife_{target}.joblib"))

    rep = pd.DataFrame(rows)
    rep.to_csv(report_path, index=False)
    return rep
