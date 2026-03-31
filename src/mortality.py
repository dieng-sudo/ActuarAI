from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _clean_cell_to_float(v) -> float:
    """Convertit ' 99 745 ' -> 99745.0 et '-' / vide -> NaN."""
    if v is None:
        return np.nan
    s = str(v).strip()
    if s == "" or s == "-" or s.startswith("-"):
        return np.nan
    s = s.replace("\xa0", " ").replace(" ", "")
    try:
        return float(s)
    except Exception:
        return np.nan


def _read_source(path: str) -> pd.DataFrame:
    """
    Lit la source TGF05 en DataFrame brut (sans header),
    depuis .csv ou .xlsx.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in (".xlsx", ".xlsm", ".xls"):
        xls = pd.ExcelFile(path)
        sheet = "TGF05" if "TGF05" in xls.sheet_names else xls.sheet_names[0]
        df = pd.read_excel(path, sheet_name=sheet, header=None)
        return df

    # CSV: lecture robuste
    attempts = []
    for sep in [";", None, ",", "\t"]:
        try:
            df = pd.read_csv(path, sep=sep, engine="python", header=None)
            attempts.append((f"sep={repr(sep)}", df.shape))
            if df.shape[0] >= 50 and df.shape[1] >= 20:
                return df
        except Exception as e:
            attempts.append((f"sep={repr(sep)} ERROR", str(e)))

    msg = ["Impossible de parser correctement la table mortalité (CSV)."]
    msg.append(f"Fichier: {path}")
    msg.append("Tentatives:")
    for a in attempts:
        msg.append(f" - {a}")
    raise ValueError("\n".join(msg))


def _find_header_row(df: pd.DataFrame) -> Tuple[int, List[int], List[int]]:
    """
    Trouve la ligne d'entête contenant 'Age' puis des années (1900..).
    Supporte années en str ("1901") ou en float (1901.0).
    Retour: (header_i, years, year_cols)
    """

    def _as_year(v) -> Optional[int]:
        if v is None:
            return None

        # Numérique (int/float numpy inclus)
        if isinstance(v, (int, np.integer)):
            y = int(v)
            return y if 1800 <= y <= 2100 else None

        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return None
            y = int(v)
            if abs(v - y) < 1e-9 and 1800 <= y <= 2100:
                return y
            return None

        # String
        s = str(v).strip()
        if re.fullmatch(r"\d{4}", s):
            y = int(s)
            return y if 1800 <= y <= 2100 else None

        # Cas "1901.0" en string
        try:
            f = float(s)
            y = int(f)
            if abs(f - y) < 1e-9 and 1800 <= y <= 2100:
                return y
        except Exception:
            pass

        return None

    for i in range(min(30, df.shape[0])):
        row = df.iloc[i].tolist()
        c0 = "" if row[0] is None else str(row[0]).strip().lower()
        if c0 not in ("age", "âge"):
            continue

        years: List[int] = []
        cols: List[int] = []

        for j in range(1, len(row)):
            y = _as_year(row[j])
            if y is not None:
                years.append(y)
                cols.append(j)

        if len(years) >= 20:
            return i, years, cols

    raise ValueError(
        "Impossible de trouver la ligne d'entête (Age + années 1900..). "
        "Le fichier n'est peut-être pas une table TGF/TGH valide."
    )


@dataclass(frozen=True)
class TGF05_Lx:
    """
    Table de mortalité générationnelle (lx) utilisable via:
      - lx(age, birth_year)
      - qx(age, birth_year)
      - tpx(age, t, birth_year)

    Supporte:
      - Excel TGF05-TGH05.xlsx (feuille 'TGF05' ou 'TGH05')
      - CSV brut (si besoin)
    """
    path: str
    sheet_name: Optional[str] = None  # "TGF05" ou "TGH05" si XLSX

    def __post_init__(self):
        object.__setattr__(self, "_lx", {})      # type: ignore
        object.__setattr__(self, "_years", [])   # type: ignore
        object.__setattr__(self, "_max_age", 0)  # type: ignore
        self._load()

    def _load(self):
        ext = os.path.splitext(self.path)[1].lower()

        if ext in (".xlsx", ".xlsm", ".xls"):
            xls = pd.ExcelFile(self.path)
            sheet = self.sheet_name or ("TGF05" if "TGF05" in xls.sheet_names else xls.sheet_names[0])
            df = pd.read_excel(self.path, sheet_name=sheet, header=None)
        else:
            df = _read_source(self.path)

        if df.shape[0] < 50 or df.shape[1] < 20:
            raise ValueError(f"Table mortalité invalide (trop petite): {df.shape}")

        header_i, years, year_cols = _find_header_row(df)

        lx: Dict[int, Dict[int, float]] = {}
        max_age = 0

        for r in range(header_i + 1, df.shape[0]):
            age_raw = df.iat[r, 0]
            if age_raw is None:
                continue
            age_s = str(age_raw).strip()
            if not re.fullmatch(r"\d+", age_s):
                continue
            age = int(age_s)
            max_age = max(max_age, age)

            row_map: Dict[int, float] = {}
            for y, c in zip(years, year_cols):
                row_map[y] = _clean_cell_to_float(df.iat[r, c])

            lx[age] = row_map

        if 0 not in lx:
            raise ValueError("Âge 0 non trouvé: parsing incorrect.")

        # Générations "exploitables" : l0 non-NaN
        good_years = [y for y in years if not np.isnan(lx[0].get(y, np.nan))]
        if len(good_years) == 0:
            raise ValueError("Aucune génération exploitable (l0 manquant partout).")

        object.__setattr__(self, "_lx", lx)
        object.__setattr__(self, "_years", sorted(good_years))
        object.__setattr__(self, "_max_age", max_age)

    def available_birth_years(self) -> List[int]:
        return list(self._years)

    def lx(self, age: int, birth_year: int) -> float:
        if birth_year not in self._years:
            raise ValueError(f"Génération {birth_year} non disponible.")
        if age not in self._lx:
            raise ValueError(f"Âge {age} hors table (max={self._max_age}).")
        v = self._lx[age].get(birth_year, np.nan)
        if np.isnan(v):
            raise ValueError(f"lx manquant pour âge={age}, année={birth_year}.")
        return float(v)

    def qx(self, age: int, birth_year: int) -> float:
        """
        q_x = (l_x - l_{x+1}) / l_x
        Protection: si l_x <= 0 => q_x = 1 (décès certain / pas d'effectif).
        """
        l_age = self.lx(age, birth_year)
        if l_age <= 0:
            return 1.0
        if age + 1 not in self._lx:
            return 1.0

        try:
            l_next = self.lx(age + 1, birth_year)
        except Exception:
            return 1.0

        return float(np.clip((l_age - l_next) / l_age, 0.0, 1.0))

    def px(self, age: int, birth_year: int) -> float:
        return 1.0 - self.qx(age, birth_year)

    def tpx(self, age: int, t: int, birth_year: int) -> float:
        """
        t p_x = l_{x+t} / l_x
        Protection: si l_x <= 0 => 0 (pour t>0) afin d'éviter division par 0.
        """
        if t <= 0:
            return 1.0

        l0 = self.lx(age, birth_year)
        if l0 <= 0:
            return 0.0

        try:
            lt = self.lx(age + t, birth_year)
        except Exception:
            return 0.0

        return float(np.clip(lt / l0, 0.0, 1.0))

