# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import openpyxl

from src.mortality import TGF05_Lx
from src.actuarial import Contract, single_premium, annual_premium

XLSM_PATH = "Deferred_Temporary_Life_Annuity_EndPay_sample_Students.xlsm"
SHEET = "DeferrTemp LifeAnnuity_End Prem"

# Inputs (sample Excel)
CELL_X = "J1"
CELL_M = "J2"
CELL_MPR = "J3"
CELL_N = "J4"
CELL_I = "J5"
CELL_A = "J6"

# Outputs (sample Excel)
CELL_AF = "K15"   # facteur m'|a_{x:n}
CELL_SP = "K11"   # prime unique
CELL_AP = "Q11"   # prime annuelle

TOL = 1e-8


def _get_float(ws, addr: str) -> float:
    v = ws[addr].value
    if v is None:
        raise ValueError(
            f"Cellule {addr} vide (None). "
            f"Astuce: si c'est une formule, Excel doit avoir enregistré une valeur calculée. "
            f"Sinon, ouvre et sauvegarde l’xlsm dans Excel/LibreOffice."
        )
    return float(v)


def main():
    wb = openpyxl.load_workbook(XLSM_PATH, data_only=True)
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

    table = TGF05_Lx("data/TGF05-TGH05.xlsx", sheet_name="TGF05")

    c = Contract(x=x, m=m, n=n, i=i, A=A, m_prime=m_prime, birth_year=2003)

    sp_py = float(single_premium(c, table))
    ap_py = float(annual_premium(c, table))
    af_py = sp_py / A

    def line(name, py, xl):
        d = py - xl
        ok = abs(d) <= TOL
        print(f"{name:18s} | Excel={xl:.12f} | Py={py:.12f} | Diff={d:.3e} | {'OK' if ok else 'NO'}")
        return ok

    print("=== Inputs Excel ===")
    print(f"x={x}, m={m}, m'={m_prime}, n={n}, i={i}, A={A}")
    print()

    ok1 = line("Annuity factor", af_py, af_excel)
    ok2 = line("Single premium", sp_py, sp_excel)
    ok3 = line("Annual premium", ap_py, ap_excel)

    print()
    if ok1 and ok2 and ok3:
        print("RESULT: ✅ MATCH (unique + annuel)")
    else:
        print("RESULT: ❌ MISMATCH")
        print("\n--- PISTES D'AJUSTEMENT (si SP matche mais AP non) ---")
        print("➡️ La prime annuelle Excel est souvent : AP = SP / ä_{x: m}")
        print("où ä_{x:m} = sum_{k=0}^{m-1} v^k * kpx (primes payées en début d'année).")
        print("Donc vérifie que annual_premium() utilise bien k = 0..m-1 (annuité à échoir).")

    assert math.isfinite(sp_py) and math.isfinite(ap_py)


if __name__ == "__main__":
    main()
