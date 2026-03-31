# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import openpyxl

from src.mortality import TGF05_Lx
from src.actuarial import Contract, single_premium, annual_premium


DEFAULT_XLSM = "Deferred_Temporary_Life_Annuity_EndPay_sample_Students.xlsm"
SHEET = "DeferrTemp LifeAnnuity_End Prem"

# Inputs
CELL_X = "J1"
CELL_M = "J2"
CELL_MPR = "J3"
CELL_N = "J4"
CELL_I = "J5"
CELL_A = "J6"

# Outputs
CELL_AF = "K15"
CELL_SP = "K11"
CELL_AP = "Q11"


def _get_float(ws, addr: str) -> float:
    v = ws[addr].value
    if v is None:
        raise ValueError(
            f"Cellule {addr} vide (None). "
            f"Astuce: ouvrir/sauvegarder le .xlsm pour figer les valeurs calculées."
        )
    return float(v)


def check_excel_vs_python(xlsm_path: str, tol: float = 1e-8, pricing_year: int = 2026) -> int:
    xlsm = Path(xlsm_path)
    if not xlsm.exists():
        print(f"❌ Excel introuvable: {xlsm_path}")
        return 2

    wb = openpyxl.load_workbook(str(xlsm), data_only=True)
    ws = wb[SHEET]

    x = int(_get_float(ws, CELL_X))
    m = int(_get_float(ws, CELL_M))
    m_prime = int(_get_float(ws, CELL_MPR))
    n = int(_get_float(ws, CELL_N))
    i = float(_get_float(ws, CELL_I))
    A = float(_get_float(ws, CELL_A))

    af_excel = _get_float(ws, CELL_AF)
    sp_excel = _get_float(ws, CELL_SP)
    ap_excel = _get_float(ws, CELL_AP)

    birth_year = pricing_year - x

    table = TGF05_Lx("data/TGF05-TGH05.xlsx", sheet_name="TGF05")
    c = Contract(x=x, m=m, n=n, i=i, A=A, m_prime=m_prime, birth_year=birth_year)

    sp_py = float(single_premium(c, table))
    ap_py = float(annual_premium(c, table))
    af_py = sp_py / A

    def ok(py: float, xl: float) -> bool:
        return abs(py - xl) <= tol

    ok_all = ok(af_py, af_excel) and ok(sp_py, sp_excel) and ok(ap_py, ap_excel)

    print("=== Excel vs Python check ===")
    print(f"pricing_year={pricing_year} -> birth_year={birth_year}")
    print(f"Factor  : Excel={af_excel:.12f} Py={af_py:.12f} Diff={(af_py-af_excel):.3e}")
    print(f"Single  : Excel={sp_excel:.12f} Py={sp_py:.12f} Diff={(sp_py-sp_excel):.3e}")
    print(f"Annual  : Excel={ap_excel:.12f} Py={ap_py:.12f} Diff={(ap_py-ap_excel):.3e}")
    print("RESULT  :", "✅ MATCH" if ok_all else "❌ MISMATCH")

    return 0 if ok_all else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xlsm", default=DEFAULT_XLSM)
    p.add_argument("--tol", type=float, default=1e-8)
    p.add_argument("--pricing-year", type=int, default=2026)
    args = p.parse_args()

    rc = check_excel_vs_python(args.xlsm, tol=args.tol, pricing_year=args.pricing_year)
    sys.exit(rc)


if __name__ == "__main__":
    main()
