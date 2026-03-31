# ActuarAI — Life Annuity (Temporary & Deferred) — IMAFA 2025-2026

This project provides:
- **Actuarial pricing** (single premium & annual premium) + **reserves** using **TGF05** mortality table.
- **Machine Learning (ML)** pricing & reserves with **at least two models** (Ridge + HistGradientBoosting).
- A **Python end-user tool** (Tkinter UI) to:
  - choose the **ML dataset size N (1..1000)**, generated **on-the-fly**,
  - train the ML models,
  - input a contract (x, m, n, i, A, m'),
  - compare Actuarial vs ML prices and reserves.

## 1) Install (uv recommended)

```bash
# from the project folder
uv venv
uv pip install -r pyproject.toml  # or: uv pip install -e .
```

If you don't use uv:

```bash
python -m venv .venv
# activate venv, then:
pip install pandas numpy scikit-learn matplotlib joblib openpyxl
```

## 2) Run the end-user tool (GUI)

```bash
python app_tk.py
```

### How to satisfy the requirement "Choose the size (N) of the ML dataset (generated on fly)"
Open the tab **ENTRAÎNEMENT ML** and click **GÉNÉRER + ENTRAÎNER** after setting:
- `N` (1..1000)
- `seed`
- `t per contract` (for reserves dataset)

This generates:
- `data/dataset_pricing.csv`
- `data/dataset_reserves.csv`
and trains models into:
- `models/*.joblib`
with scores stored in:
- `outputs/model_scores_pricing.csv`
- `outputs/model_scores_reserves.csv`

## 3) CLI (optional)

Example:

```bash
python main.py --x 40 --m 10 --m_prime 20 --n 30 --i 0.02 --A 400 --birth_year 1975 --t 5
```

To retrain on-the-fly:

```bash
python main.py --train --N 500 --seed 42 --x 40 --m 10 --m_prime 20 --n 30 --i 0.02 --A 400 --birth_year 1975 --t 5
```

## Data
- Mortality table file: `data/TGF05-TGH05.xlsx` (sheet `TGF05`)
