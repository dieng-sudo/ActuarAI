from __future__ import annotations

import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def rmse(y, yhat) -> float:
    return float(np.sqrt(mean_squared_error(y, yhat)))


def mape_robuste(y, yhat, min_abs_y: float = 100.0) -> float:
    """
    MAPE robuste (Mean Absolute Percentage Error).
    On ignore les lignes où |y| < min_abs_y, sinon explosion quand y≈0 (ex: réserve à t=m'+n).
    """
    y = np.array(y, dtype=float)
    yhat = np.array(yhat, dtype=float)

    mask = np.abs(y) >= float(min_abs_y)
    if mask.sum() == 0:
        return float("nan")

    return float(np.mean(np.abs(yhat[mask] - y[mask]) / np.abs(y[mask])))


def nrmse_by_mean_abs(y, yhat, eps: float = 1e-9) -> float:
    """
    NRMSE = RMSE / mean(|y|)
    (utile quand on compare des grandeurs de tailles différentes)
    """
    y = np.array(y, dtype=float)
    denom = float(np.mean(np.abs(y))) + float(eps)
    return rmse(y, yhat) / denom


def main(n_sample_pricing: int = 1000, n_sample_reserves: int = 2000, seed: int = 42):
    # Chargement modèles
    m_sp = joblib.load("models/hgb_single_premium_act.joblib")
    m_ap = joblib.load("models/hgb_annual_premium_act.joblib")
    m_vt = joblib.load("models/hgb_reserve_act.joblib")

    # =======================
    # Pricing dataset
    # =======================
    p = pd.read_csv("data/dataset_pricing.csv")
    p = p.sample(n=min(n_sample_pricing, len(p)), random_state=seed).reset_index(drop=True)

    Xp = p[["x", "m", "m_prime", "n", "i", "A", "birth_year"]]
    y_sp = p["single_premium_act"].values
    y_ap = p["annual_premium_act"].values

    sp_hat = m_sp.predict(Xp)
    ap_hat = m_ap.predict(Xp)

    # =======================
    # Reserves dataset
    # =======================
    r = pd.read_csv("data/dataset_reserves.csv")
    r = r.sample(n=min(n_sample_reserves, len(r)), random_state=seed).reset_index(drop=True)

    Xr = r[["x", "m", "m_prime", "n", "i", "A", "birth_year", "t"]]
    y_vt = r["reserve_act"].values

    vt_hat = m_vt.predict(Xr)

    # =======================
    # Report
    # =======================
    report = [
        {
            "task": "pricing_single",
            "mae": float(mean_absolute_error(y_sp, sp_hat)),
            "rmse": rmse(y_sp, sp_hat),
            "r2": float(r2_score(y_sp, sp_hat)),
            "mape_robuste": mape_robuste(y_sp, sp_hat, min_abs_y=100.0),
            "nrmse_mean_abs": nrmse_by_mean_abs(y_sp, sp_hat),
            "n": int(len(p)),
        },
        {
            "task": "pricing_annual",
            "mae": float(mean_absolute_error(y_ap, ap_hat)),
            "rmse": rmse(y_ap, ap_hat),
            "r2": float(r2_score(y_ap, ap_hat)),
            "mape_robuste": mape_robuste(y_ap, ap_hat, min_abs_y=100.0),
            "nrmse_mean_abs": nrmse_by_mean_abs(y_ap, ap_hat),
            "n": int(len(p)),
        },
        {
            "task": "reserve",
            "mae": float(mean_absolute_error(y_vt, vt_hat)),
            "rmse": rmse(y_vt, vt_hat),
            "r2": float(r2_score(y_vt, vt_hat)),
            # IMPORTANT: réserve peut être 0 => MAPE classique explose, donc robuste
            "mape_robuste": mape_robuste(y_vt, vt_hat, min_abs_y=100.0),
            "nrmse_mean_abs": nrmse_by_mean_abs(y_vt, vt_hat),
            "n": int(len(r)),
        },
    ]

    out = pd.DataFrame(report)

    # Sauvegarde
    out.to_csv("outputs/batch_eval_report.csv", index=False)

    # Affichage
    pd.set_option("display.width", 120)
    pd.set_option("display.max_columns", 20)
    print(out)


if __name__ == "__main__":
    main()

