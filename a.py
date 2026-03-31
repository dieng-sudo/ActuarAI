# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.image as mpimg

from src.mortality import TGF05_Lx
from src.actuarial import Contract, single_premium, annual_premium, reserve
from src import dataset as ds
from src.ml import train_models_pricing, train_models_reserves, train_models_nonlife

# NON-LIFE
from src.nonlife import NonLifeContract, expected_pure_premium, expected_loaded_premium
from scripts.nonlife_plots import generate_nonlife_plots


APP_TITLE = "ActuarAI – Life Annuity (Temporary & Deferred) – Pricing & Reserves"


def _fmt(x: float | int | None, nd: int = 6) -> str:
    if x is None:
        return ""
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


class ActuarAIApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1180x700")
        self.minsize(1120, 650)

        # Style
        self.style = ttk.Style(self)
        try:
            self.style.theme_use("clam")
        except Exception:
            pass

        self.style.configure("TNotebook.Tab", padding=[10, 6])
        self.style.configure("Treeview", rowheight=26)
        self.style.configure("Treeview.Heading", font=("Arial", 10, "bold"))

        # Mortality table
        self.table = TGF05_Lx("data/TGF05-TGH05.xlsx", sheet_name="TGF05")

        # Models (can be None if not trained yet)
        self.m_sp = None
        self.m_ap = None
        self.m_vt = None
        self._reload_models()

        # Status
        self.status = tk.StringVar(value="Prêt.")
        self._build_ui()

        # Self-test Excel on startup
        self.after(500, self._run_excel_self_test)

    # -------------------------------------------------
    # Excel self-test (startup)
    # -------------------------------------------------
    def _run_excel_self_test(self):
        try:
            try:
                from scripts.prof_check import check_excel_vs_python
            except ModuleNotFoundError:
                project_root = Path(__file__).resolve().parent
                if str(project_root) not in sys.path:
                    sys.path.insert(0, str(project_root))
                from scripts.prof_check import check_excel_vs_python

            rc = check_excel_vs_python(
                "Deferred_Temporary_Life_Annuity_EndPay_sample_Students.xlsm",
                tol=1e-8,
                pricing_year=2026,
            )
            if rc == 0:
                print("Excel self-test: OK")
                self.set_status("Excel self-test: OK")
            else:
                self.set_status("Excel self-test: MISMATCH")
                messagebox.showwarning("Excel Test", "Mismatch with Excel reference.")
        except Exception as e:
            print("Excel self-test failed:", e)

    # -------------------------
    # UI
    # -------------------------
    def _build_ui(self):
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        left = ttk.Frame(root)
        left.pack(side="left", fill="y", padx=(0, 10))

        right = ttk.Frame(root)
        right.pack(side="left", fill="both", expand=True)

        self._build_inputs(left)
        self._build_tabs(right)

        bar = ttk.Frame(self, padding=(6, 6))
        bar.pack(fill="x")
        ttk.Label(bar, textvariable=self.status).pack(anchor="w")

    def _build_inputs(self, parent: ttk.Frame):
        box = ttk.LabelFrame(parent, text="Paramètres du contrat", padding=10)
        box.pack(fill="x")

        self.var_x = tk.StringVar(value="30")
        self.var_m = tk.StringVar(value="10")
        self.var_n = tk.StringVar(value="20")
        self.var_i = tk.StringVar(value="0.01")
        self.var_A = tk.StringVar(value="1000")
        self.var_mprime = tk.StringVar(value="0")
        self.var_birth = tk.StringVar(value="1995")
        self.var_t = tk.StringVar(value="5")

        g = ttk.Frame(box)
        g.pack(fill="x")

        def add_row(r: int, label: str, var: tk.StringVar):
            ttk.Label(g, text=label).grid(row=r, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(g, textvariable=var, width=16).grid(row=r, column=1, sticky="w", padx=4, pady=4)

        add_row(0, "Âge x:", self.var_x)
        add_row(1, "m (nb primes):", self.var_m)
        add_row(2, "n (durée rente):", self.var_n)
        add_row(3, "i (taux):", self.var_i)
        add_row(4, "A (montant):", self.var_A)
        add_row(5, "m' (différé):", self.var_mprime)
        add_row(6, "Année naissance:", self.var_birth)
        add_row(7, "t (réserve V_t):", self.var_t)

        btns = ttk.Frame(parent, padding=(0, 10, 0, 0))
        btns.pack(fill="x")
        ttk.Button(btns, text="Calculer (Actuariel vs ML)", command=self.on_compute).pack(fill="x")

        ttk.Separator(parent).pack(fill="x", pady=10)

        hint = ttk.Label(
            parent,
            text="Astuce : pour respecter l'exigence du prof,\nva dans l'onglet ENTRAÎNEMENT ML et choisis N.",
            foreground="#555",
        )
        hint.pack(anchor="w")

    def _build_tabs(self, parent: ttk.Frame):
        self.nb = ttk.Notebook(parent)
        self.nb.pack(fill="both", expand=True)

        tab1 = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab1, text="SYNTHÈSE")

        tab2 = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab2, text="COURBE RÉSERVE + PRIMES")

        tab3 = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab3, text="ENTRAÎNEMENT ML")

        tab4 = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab4, text="INDICATEURS ML")

        tab5 = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab5, text="PORTEFEUILLE")

        tab6 = ttk.Frame(self.nb, padding=10)
        self.nb.add(tab6, text="NON LIFE")

        self._build_tab_summary(tab1)
        self._build_tab_curve(tab2)
        self._build_tab_training(tab3)
        self._build_tab_kpi(tab4)
        self._build_tab_portfolio(tab5)
        self._build_tab_nonlife(tab6)

    def _build_tab_summary(self, parent: ttk.Frame):
        cols = ("quantite", "actuariel", "ml_hgb", "ecart", "pct_err")
        self.tree = ttk.Treeview(parent, columns=cols, show="headings", height=9)

        headings = {
            "quantite": "QUANTITÉ",
            "actuariel": "ACTUARIEL",
            "ml_hgb": "ML (HGB)",
            "ecart": "DIFF",
            "pct_err": "% ERR",
        }
        widths = {"quantite": 200, "actuariel": 160, "ml_hgb": 160, "ecart": 140, "pct_err": 120}

        for c in cols:
            self.tree.heading(c, text=headings[c])
            self.tree.column(c, width=widths[c], anchor="center")

        self.tree.pack(fill="both", expand=True)

        note = ttk.Label(
            parent,
            text="Les prédictions ML utilisent les modèles HGB (ré-entraînés via l'onglet ENTRAÎNEMENT ML).",
            foreground="#555",
        )
        note.pack(anchor="w", pady=(8, 0))

    def _build_tab_curve(self, parent: ttk.Frame):
        box = ttk.LabelFrame(parent, text="Courbes (V_t, primes, prime de risque)", padding=10)
        box.pack(fill="both", expand=True)

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Réserve V_t + Primes")
        self.ax.set_xlabel("t")
        self.ax.set_ylabel("Valeur")

        self.canvas = FigureCanvasTkAgg(self.fig, master=box)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        ttk.Button(parent, text="Tracer la courbe", command=self.on_plot_curve).pack(anchor="w", pady=(10, 0))

    # -------------------------
    # Training (ML on-the-fly)
    # -------------------------
    def _apply_spec_grids(self):
        ds.GRID_X = [20, 30, 40, 50, 60]
        ds.GRID_M = [1, 5, 10, 20, 30, 40]
        ds.GRID_MPRIME = [0, 1, 5, 10, 20, 30, 40]
        ds.GRID_N = [1, 5, 10, 20, 30, 40, 50, 60]
        ds.GRID_I = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025]
        ds.GRID_A = [50.0, 100.0, 200.0, 400.0, 800.0, 1000.0, 2000.0]

    def _reload_models(self):
        try:
            self.m_sp = joblib.load("models/hgb_single_premium_act.joblib")
            self.m_ap = joblib.load("models/hgb_annual_premium_act.joblib")
            self.m_vt = joblib.load("models/hgb_reserve_act.joblib")
            self.set_status("Modèles ML rechargés (HGB).")
        except Exception:
            self.m_sp = None
            self.m_ap = None
            self.m_vt = None

    def _build_tab_training(self, parent: ttk.Frame):
        box = ttk.LabelFrame(parent, text="Génération dataset + entraînement (ON THE FLY)", padding=10)
        box.pack(fill="x")

        self.var_N = tk.StringVar(value="500")
        self.var_seed = tk.StringVar(value="42")
        self.var_test = tk.StringVar(value="0.2")
        self.var_t_per = tk.StringVar(value="10")

        grid = ttk.Frame(box)
        grid.pack(fill="x")

        ttk.Label(grid, text="Taille dataset N (1..1000):").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(grid, textvariable=self.var_N, width=12).grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(grid, text="Seed:").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(grid, textvariable=self.var_seed, width=12).grid(row=0, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(grid, text="Test size (ex 0.2):").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(grid, textvariable=self.var_test, width=12).grid(row=1, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(grid, text="t/contrat (réserves):").grid(row=1, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(grid, textvariable=self.var_t_per, width=12).grid(row=1, column=3, sticky="w", padx=4, pady=4)

        btns = ttk.Frame(box)
        btns.pack(fill="x", pady=(8, 0))

        ttk.Button(btns, text="GÉNÉRER + ENTRAÎNER", command=self.on_train_ml).pack(side="left")
        ttk.Label(btns, text="(met à jour data/*.csv, outputs/*.csv, models/*.joblib)", foreground="#555").pack(
            side="left", padx=10
        )

        scores = ttk.LabelFrame(parent, text="Scores modèles (MAE / RMSE / R²)", padding=10)
        scores.pack(fill="both", expand=True, pady=(10, 0))

        cols = ("model_name", "target", "mae", "rmse", "r2", "n_train", "n_test")
        self.tree_scores = ttk.Treeview(scores, columns=cols, show="headings", height=10)

        headers = {
            "model_name": "MODÈLE",
            "target": "CIBLE",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
            "n_train": "N TRAIN",
            "n_test": "N TEST",
        }
        widths = {
            "model_name": 120,
            "target": 220,
            "mae": 120,
            "rmse": 120,
            "r2": 120,
            "n_train": 100,
            "n_test": 100,
        }

        for ccol in cols:
            self.tree_scores.heading(ccol, text=headers[ccol])
            self.tree_scores.column(ccol, width=widths[ccol], anchor="center")

        self.tree_scores.pack(fill="both", expand=True)

        hint = ttk.Label(
            parent,
            text="Astuce : choisis N=300..1000 pour de meilleures prédictions (au prix d'un entraînement plus long).",
            foreground="#555",
        )
        hint.pack(anchor="w", pady=(8, 0))

    def on_train_ml(self):
        try:
            N = int(self.var_N.get())
            seed = int(self.var_seed.get())
            test_size = float(self.var_test.get())
            t_per = int(self.var_t_per.get())
        except Exception:
            messagebox.showerror("Entrée invalide", "Vérifie N, seed, test_size et t/contrat.")
            return

        if not (1 <= N <= 1000):
            messagebox.showerror("N invalide", "N doit être compris entre 1 et 1000.")
            return
        if not (0.05 <= test_size <= 0.5):
            messagebox.showerror("Test size invalide", "Test size doit être entre 0.05 et 0.5 (ex: 0.2).")
            return
        if t_per < 1:
            messagebox.showerror("t/contrat invalide", "t/contrat doit être >= 1.")
            return

        self.set_status("Génération datasets + entraînement ML en cours...")

        try:
            self._apply_spec_grids()

            ds.generate_pricing_dataset(self.table, N=N, seed=seed, out_path="data/dataset_pricing.csv")
            ds.generate_reserves_dataset(
                self.table, N_contracts=N, seed=seed + 1, t_per_contract=t_per, out_path="data/dataset_reserves.csv"
            )

            rep_p = train_models_pricing(
                data_path="data/dataset_pricing.csv",
                out_dir="models",
                report_path="outputs/model_scores_pricing.csv",
                test_size=test_size,
                seed=seed,
            )
            rep_r = train_models_reserves(
                data_path="data/dataset_reserves.csv",
                out_dir="models",
                report_path="outputs/model_scores_reserves.csv",
                test_size=test_size,
                seed=seed + 1,
            )

            for item in self.tree_scores.get_children():
                self.tree_scores.delete(item)

            rep = pd.concat([rep_p, rep_r], ignore_index=True)
            for _, row in rep.iterrows():
                self.tree_scores.insert(
                    "",
                    "end",
                    values=(
                        row["model_name"],
                        row["target"],
                        f'{row["mae"]:.6f}',
                        f'{row["rmse"]:.6f}',
                        f'{row["r2"]:.6f}',
                        int(row["n_train"]),
                        int(row["n_test"]),
                    ),
                )

            self._reload_models()
            self.set_status(f"OK — entraînement terminé (N={N}).")
            messagebox.showinfo("Entraînement terminé", f"Dataset généré + modèles entraînés.\nN = {N}")

        except Exception as e:
            self.set_status("Erreur entraînement.")
            messagebox.showerror("Erreur", f"Erreur pendant génération/entraînement.\n\nDétail: {e}")

    # -------------------------
    # KPI tab (table + learning curves) — scrollable
    # -------------------------
    def _build_tab_kpi(self, parent: ttk.Frame):
        container = ttk.Frame(parent)
        container.pack(fill="both", expand=True)

        c = tk.Canvas(container, highlightthickness=0)
        sb = ttk.Scrollbar(container, orient="vertical", command=c.yview)
        c.configure(yscrollcommand=sb.set)

        sb.pack(side="right", fill="y")
        c.pack(side="left", fill="both", expand=True)

        inner = ttk.Frame(c)
        inner_id = c.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_configure(event):
            c.configure(scrollregion=c.bbox("all"))

        def _on_canvas_configure(event):
            c.itemconfigure(inner_id, width=event.width)

        inner.bind("<Configure>", _on_inner_configure)
        c.bind("<Configure>", _on_canvas_configure)

        def _on_mousewheel(event):
            if event.num == 4:
                c.yview_scroll(-1, "units")
            elif event.num == 5:
                c.yview_scroll(1, "units")

        c.bind_all("<Button-4>", _on_mousewheel)
        c.bind_all("<Button-5>", _on_mousewheel)

        # KPI table
        box = ttk.LabelFrame(inner, text="Indicateurs ML (depuis outputs/*.csv)", padding=10)
        box.pack(fill="x")

        cols = ("file", "model_name", "target", "mae", "rmse", "r2", "n_train", "n_test")
        self.tree_kpi = ttk.Treeview(box, columns=cols, show="headings", height=12)

        heads = {
            "file": "FICHIER",
            "model_name": "MODÈLE",
            "target": "CIBLE",
            "mae": "MAE",
            "rmse": "RMSE",
            "r2": "R²",
            "n_train": "N TRAIN",
            "n_test": "N TEST",
        }
        widths = {
            "file": 250,
            "model_name": 110,
            "target": 220,
            "mae": 110,
            "rmse": 110,
            "r2": 110,
            "n_train": 90,
            "n_test": 90,
        }

        for col in cols:
            self.tree_kpi.heading(col, text=heads[col])
            self.tree_kpi.column(col, width=widths[col], anchor="center")

        self.tree_kpi.pack(fill="x")

        btns = ttk.Frame(inner)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Rafraîchir les KPI", command=self.on_refresh_kpi).pack(side="left")

        # Learning curves
        figbox = ttk.LabelFrame(inner, text="Learning Curves (PNG dans outputs/)", padding=10)
        figbox.pack(fill="both", expand=True, pady=(10, 0))

        images = [
            ("Annual premium — Ridge", "outputs/learning_curve_annual_premium_ridge.png"),
            ("Annual premium — HGB", "outputs/learning_curve_annual_premium_hgb.png"),
            ("Reserve — Ridge", "outputs/learning_curve_reserve_ridge.png"),
            ("Reserve — HGB", "outputs/learning_curve_reserve_hgb.png"),
        ]

        found_any = False
        for title, img_path in images:
            p = Path(img_path)
            if not p.exists():
                continue

            found_any = True
            ttk.Label(figbox, text=title, font=("Arial", 10, "bold")).pack(anchor="w", pady=(6, 2))

            try:
                img = mpimg.imread(str(p))
            except Exception:
                ttk.Label(figbox, text=f"(Impossible de lire {img_path})", foreground="#a00").pack(anchor="w")
                continue

            fig = Figure(figsize=(7.4, 2.8), dpi=100)
            ax = fig.add_subplot(111)
            ax.imshow(img)
            ax.axis("off")

            fig_canvas = FigureCanvasTkAgg(fig, master=figbox)
            fig_canvas.get_tk_widget().pack(fill="x", pady=(0, 8))
            fig_canvas.draw()

        if not found_any:
            ttk.Label(
                figbox,
                text="Aucune learning curve trouvée. Lance : uv run python -m scripts.learning_curves",
                foreground="#a00",
            ).pack(anchor="w")

        self.on_refresh_kpi()

    def on_refresh_kpi(self):
        for item in self.tree_kpi.get_children():
            self.tree_kpi.delete(item)

        files = [
            "outputs/model_scores_pricing.csv",
            "outputs/model_scores_reserves.csv",
            "outputs/model_scores_nonlife.csv",
        ]
        for fpath in files:
            try:
                df = pd.read_csv(fpath)
            except Exception:
                continue

            for _, r in df.iterrows():
                self.tree_kpi.insert(
                    "",
                    "end",
                    values=(
                        fpath,
                        r.get("model_name", ""),
                        r.get("target", ""),
                        _fmt(r.get("mae", np.nan)),
                        _fmt(r.get("rmse", np.nan)),
                        _fmt(r.get("r2", np.nan)),
                        int(r.get("n_train", 0)),
                        int(r.get("n_test", 0)),
                    ),
                )
        self.set_status("KPI rafraîchis.")

    # -------------------------
    # Portfolio tab
    # -------------------------
    def _build_tab_portfolio(self, parent: ttk.Frame):
        box = ttk.LabelFrame(parent, text="Portefeuille (CSV) – comparaison actuariel vs ML", padding=10)
        box.pack(fill="both", expand=True)

        ttk.Button(box, text="Charger un CSV de contrats", command=self.on_load_portfolio).pack(anchor="w")

        self.txt_port = tk.Text(box, height=20, wrap="word")
        self.txt_port.pack(fill="both", expand=True, pady=(10, 0))
        self.txt_port.insert("end", "Format attendu CSV : x,m,n,i,A,m_prime,birth_year,t\n")

    def on_load_portfolio(self):
        path = filedialog.askopenfilename(
            title="Choisir un fichier CSV",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")]
        )
        if not path:
            return

        try:
            df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("Erreur", f"Impossible de lire le CSV.\n\nDétail: {e}")
            return

        required = {"x", "m", "n", "i", "A", "m_prime", "birth_year", "t"}
        if not required.issubset(set(df.columns)):
            messagebox.showerror(
                "CSV invalide",
                f"Colonnes requises : {sorted(required)}\nColonnes trouvées : {list(df.columns)}"
            )
            return

        rows = []
        for _, r in df.iterrows():
            c0 = Contract(
                x=int(r["x"]),
                m=int(r["m"]),
                n=int(r["n"]),
                i=float(r["i"]),
                A=float(r["A"]),
                m_prime=int(r["m_prime"]),
                birth_year=int(r["birth_year"]),
            )
            t = int(r["t"])

            sp_act = float(single_premium(c0, self.table))
            vt_act = float(reserve(c0, self.table, t=t))

            sp_ml = np.nan
            vt_ml = np.nan

            if self.m_sp is not None:
                Xp = pd.DataFrame([{
                    "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                    "birth_year": c0.birth_year
                }])
                sp_ml = float(self.m_sp.predict(Xp)[0])

            if self.m_vt is not None:
                t_end = c0.m_prime + c0.n
                if t >= t_end:
                    vt_ml = 0.0
                else:
                    Xr = pd.DataFrame([{
                        "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                        "birth_year": c0.birth_year, "t": t
                    }])
                    vt_ml = max(0.0, float(self.m_vt.predict(Xr)[0]))

            rows.append({
                "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                "birth_year": c0.birth_year, "t": t,
                "single_premium_act": sp_act,
                "single_premium_ml": sp_ml,
                "reserve_act": vt_act,
                "reserve_ml": vt_ml,
            })

        out = pd.DataFrame(rows)
        self.txt_port.delete("1.0", "end")
        self.txt_port.insert("end", out.head(50).to_string(index=False))
        self.txt_port.insert("end", "\n\n(affichage limité aux 50 premières lignes)")
        self.set_status("Portefeuille chargé.")

    # -------------------------
    # NON-LIFE tab (+ plots)
    # -------------------------
    def _build_tab_nonlife(self, parent: ttk.Frame):
        box = ttk.LabelFrame(parent, text="NON-LIFE — Frequency × Severity", padding=10)
        box.pack(fill="x")

        self.nl_exposure = tk.StringVar(value="1.0")
        self.nl_loading = tk.StringVar(value="0.15")
        self.nl_age = tk.StringVar(value="35")
        self.nl_region = tk.StringVar(value="0")
        self.nl_bonus = tk.StringVar(value="1.0")
        self.nl_vehicle = tk.StringVar(value="15000")

        g = ttk.Frame(box)
        g.pack(fill="x")

        def add_row(r, lab, var):
            ttk.Label(g, text=lab).grid(row=r, column=0, sticky="w", padx=4, pady=4)
            ttk.Entry(g, textvariable=var, width=14).grid(row=r, column=1, sticky="w", padx=4, pady=4)

        add_row(0, "Exposure (années):", self.nl_exposure)
        add_row(1, "Loading (ex 0.15):", self.nl_loading)
        add_row(2, "Âge conducteur:", self.nl_age)
        add_row(3, "Région (0..3):", self.nl_region)
        add_row(4, "Bonus-malus (0.5..1.5):", self.nl_bonus)
        add_row(5, "Valeur véhicule:", self.nl_vehicle)

        btns = ttk.Frame(parent)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Calculer NON-LIFE (actuariel)", command=self.on_compute_nonlife).pack(side="left")

        train = ttk.LabelFrame(parent, text="Dataset + entraînement NON-LIFE", padding=10)
        train.pack(fill="x", pady=(12, 0))

        self.nl_N = tk.StringVar(value="2000")
        self.nl_seed = tk.StringVar(value="42")
        self.nl_test = tk.StringVar(value="0.2")

        gt = ttk.Frame(train)
        gt.pack(fill="x")

        ttk.Label(gt, text="Taille dataset N:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        ttk.Entry(gt, textvariable=self.nl_N, width=12).grid(row=0, column=1, sticky="w", padx=4, pady=4)

        ttk.Label(gt, text="Seed:").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        ttk.Entry(gt, textvariable=self.nl_seed, width=12).grid(row=0, column=3, sticky="w", padx=4, pady=4)

        ttk.Label(gt, text="Test size:").grid(row=0, column=4, sticky="w", padx=4, pady=4)
        ttk.Entry(gt, textvariable=self.nl_test, width=12).grid(row=0, column=5, sticky="w", padx=4, pady=4)

        ttk.Button(train, text="GÉNÉRER + ENTRAÎNER (NON-LIFE)", command=self.on_train_nonlife).pack(
            anchor="w", pady=(6, 0)
        )
        ttk.Button(train, text="TRACER GRAPHES (NON-LIFE)", command=self.on_plot_nonlife).pack(
            anchor="w", pady=(6, 0)
        )

        out = ttk.LabelFrame(parent, text="Résultats NON-LIFE", padding=10)
        out.pack(fill="both", expand=True, pady=(12, 0))

        self.txt_nonlife = tk.Text(out, height=14, wrap="word")
        self.txt_nonlife.pack(fill="both", expand=True)

        self.txt_nonlife.insert(
            "end",
            "• Prime pure = E[N]×E[Z] avec N~Poisson(λ×exposure) et Z sévérité moyenne.\n"
            "• Prime commerciale = (1+loading)×Prime pure.\n",
        )

    def on_compute_nonlife(self):
        try:
            c0 = NonLifeContract(
                exposure=float(self.nl_exposure.get()),
                loading=float(self.nl_loading.get()),
                age=int(float(self.nl_age.get())),
                region=int(float(self.nl_region.get())),
                bonus=float(self.nl_bonus.get()),
                vehicle_value=float(self.nl_vehicle.get()),
            )
        except Exception:
            messagebox.showerror("Erreur", "Paramètres NON-LIFE invalides.")
            return

        pp = expected_pure_premium(c0)
        lp = expected_loaded_premium(c0)

        self.txt_nonlife.delete("1.0", "end")
        self.txt_nonlife.insert("end", "=== NON-LIFE (actuariel) ===\n")
        self.txt_nonlife.insert("end", f"Prime pure (E[S])     : {pp:,.4f}\n")
        self.txt_nonlife.insert("end", f"Prime commerciale     : {lp:,.4f}\n")
        self.txt_nonlife.insert("end", "\n(Modèle fréquence-sévérité : Poisson × Gamma)\n")

        self.set_status("NON-LIFE calculé.")

    def on_train_nonlife(self):
        try:
            N = int(self.nl_N.get())
            seed = int(self.nl_seed.get())
            test_size = float(self.nl_test.get())
        except Exception:
            messagebox.showerror("Erreur", "N / seed / test_size invalides.")
            return

        if N < 200:
            messagebox.showwarning("N faible", "Recommandé: N >= 1000 pour NON-LIFE.")
        if not (0.05 <= test_size <= 0.5):
            messagebox.showerror("Erreur", "test_size doit être entre 0.05 et 0.5.")
            return

        self.set_status("NON-LIFE: génération dataset + entraînement...")

        try:
            ds.generate_nonlife_dataset(N=N, seed=seed, out_path="data/dataset_nonlife.csv")
            rep = train_models_nonlife(
                data_path="data/dataset_nonlife.csv",
                out_dir="models",
                report_path="outputs/model_scores_nonlife.csv",
                test_size=test_size,
                seed=seed,
            )

            self.txt_nonlife.insert("end", "\n=== Training NON-LIFE terminé ===\n")
            self.txt_nonlife.insert("end", rep.to_string(index=False))
            self.txt_nonlife.insert("end", "\n\nFichier: outputs/model_scores_nonlife.csv\n")

            self.set_status("NON-LIFE: entraînement terminé.")
        except Exception as e:
            self.set_status("NON-LIFE: erreur.")
            messagebox.showerror("Erreur", f"NON-LIFE: échec génération/entraînement.\n\nDétail: {e}")

    def on_plot_nonlife(self):
        try:
            paths = generate_nonlife_plots(
                data_path="data/dataset_nonlife.csv",
                models_dir="models",
                out_dir="outputs",
            )
            if not paths:
                messagebox.showwarning(
                    "NON-LIFE plots",
                    "Aucun plot généré. Vérifie que data/dataset_nonlife.csv existe et que les colonnes sont présentes.",
                )
                return

            msg = "Plots NON-LIFE générés dans outputs/ :\n\n" + "\n".join(f"- {v}" for v in paths.values())
            messagebox.showinfo("NON-LIFE plots", msg)
            self.set_status("NON-LIFE: plots générés.")
        except Exception as e:
            messagebox.showerror("NON-LIFE plots", f"Erreur génération plots.\n\nDétail: {e}")

    # -------------------------
    # Helpers
    # -------------------------
    def set_status(self, msg: str):
        self.status.set(msg)
        self.update_idletasks()

    def read_inputs(self) -> Contract:
        x = int(float(self.var_x.get()))
        m = int(float(self.var_m.get()))
        n = int(float(self.var_n.get()))
        i = float(self.var_i.get())
        A = float(self.var_A.get())
        m_prime = int(float(self.var_mprime.get()))
        birth_year = int(float(self.var_birth.get()))
        return Contract(x=x, m=m, n=n, i=i, A=A, m_prime=m_prime, birth_year=birth_year)

    def _qx_from_lx(self, age: int, birth_year: int) -> float:
        try:
            lx = float(self.table.lx(age, birth_year))
            lx1 = float(self.table.lx(age + 1, birth_year))
            if lx <= 0:
                return float("nan")
            q = 1.0 - (lx1 / lx)
            return float(min(1.0, max(0.0, q)))
        except Exception:
            return float("nan")

    def _risk_premium_series(self, c0: Contract, t_max: int) -> list[float]:
        v = 1.0 / (1.0 + c0.i)
        prs: list[float] = []
        for t in range(0, t_max + 1):
            q = self._qx_from_lx(c0.x + t, c0.birth_year)
            try:
                vt_next = float(reserve(c0, self.table, t=t + 1))
            except Exception:
                vt_next = float("nan")
            prs.append(v * q * vt_next)
        return prs

    # -------------------------
    # Core actions
    # -------------------------
    def on_compute(self):
        try:
            c0 = self.read_inputs()
            t = int(float(self.var_t.get()))
        except Exception:
            messagebox.showerror("Erreur", "Paramètres invalides.")
            return

        try:
            sp_act = float(single_premium(c0, self.table))
            ap_act = float(annual_premium(c0, self.table))
            vt_act = float(reserve(c0, self.table, t=t))
        except Exception as e:
            messagebox.showerror("Erreur actuarielle", f"Impossible de calculer l'actuariel.\n\nDétail: {e}")
            return

        sp_ml = ap_ml = vt_ml = None
        if self.m_sp is not None and self.m_ap is not None and self.m_vt is not None:
            try:
                Xp = pd.DataFrame([{
                    "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                    "birth_year": c0.birth_year
                }])
                sp_ml = float(self.m_sp.predict(Xp)[0])
                ap_ml = float(self.m_ap.predict(Xp)[0])

                Xr = pd.DataFrame([{
                    "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                    "birth_year": c0.birth_year, "t": t
                }])
                vt_ml = float(self.m_vt.predict(Xr)[0])
            except Exception as e:
                messagebox.showwarning("ML", f"Erreur prédiction ML.\n\nDétail: {e}")

        for item in self.tree.get_children():
            self.tree.delete(item)

        def add_row(name: str, act: float, ml: float | None):
            if ml is None:
                self.tree.insert("", "end", values=(name, _fmt(act), "", "", ""))
                return
            diff = ml - act
            pct = 100.0 * diff / act if abs(act) > 1e-12 else np.nan
            self.tree.insert("", "end", values=(name, _fmt(act), _fmt(ml), _fmt(diff), _fmt(pct, 3)))

        add_row("Prime unique", sp_act, sp_ml)
        add_row("Prime annuelle", ap_act, ap_ml)
        add_row(f"Réserve V_t (t={t})", vt_act, vt_ml)

        self.set_status("Calcul terminé.")

    def on_plot_curve(self):
        try:
            c0 = self.read_inputs()
        except Exception:
            messagebox.showerror("Erreur", "Paramètres invalides.")
            return

        t_end = c0.m_prime + c0.n
        t_max = t_end + 5
        ts = list(range(0, t_max + 1))

        vt_act = []
        vt_ml = []

        for t in ts:
            try:
                if t >= t_end:
                    vt_act.append(0.0)
                else:
                    vt_act.append(float(reserve(c0, self.table, t=t)))
            except Exception:
                vt_act.append(np.nan)

            if self.m_vt is None:
                vt_ml.append(np.nan)
            else:
                try:
                    if t >= t_end:
                        vt_ml.append(0.0)
                    else:
                        Xr = pd.DataFrame([{
                            "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                            "birth_year": c0.birth_year, "t": t
                        }])
                        pred = float(self.m_vt.predict(Xr)[0])
                        vt_ml.append(max(0.0, pred))
                except Exception:
                    vt_ml.append(np.nan)

        try:
            P_act = float(annual_premium(c0, self.table))
        except Exception:
            P_act = np.nan

        P_ml = np.nan
        if self.m_ap is not None:
            try:
                Xp = pd.DataFrame([{
                    "x": c0.x, "m": c0.m, "m_prime": c0.m_prime, "n": c0.n, "i": c0.i, "A": c0.A,
                    "birth_year": c0.birth_year
                }])
                P_ml = float(self.m_ap.predict(Xp)[0])
            except Exception:
                P_ml = np.nan

        pr = self._risk_premium_series(c0, t_max)

        self.ax.clear()
        self.ax.set_title("Réserve V_t + Primes (Actuariel vs ML)")
        self.ax.set_xlabel("t")
        self.ax.set_ylabel("Valeur")

        self.ax.plot(ts, vt_act, label="Provision V_t (Actuariel)")
        self.ax.plot(ts, vt_ml, label="Provision V_t (ML HGB)")
        self.ax.plot(ts, [P_act] * len(ts), label="Prime nivelée P (Actuariel)")
        self.ax.plot(ts, [P_ml] * len(ts), label="Prime nivelée P (ML HGB)")
        self.ax.plot(ts, pr, label="Prime de risque PR_t (approx)")

        self.ax.legend()
        self.canvas.draw()
        self.set_status("Courbe mise à jour.")


if __name__ == "__main__":
    app = ActuarAIApp()
    app.mainloop()
