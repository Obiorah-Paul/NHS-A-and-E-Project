"""
Full Tkinter desktop GUI with warm NHS clinical theme.
Window title: NHS A&E Forecasting System — CNN-LSTM Hybrid | Paul Obiorah B01802930 | UWS
"""

import os
import sys
import json
import threading
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.ticker as mticker

# ── Resource path (PyInstaller .exe compatibility) ────────────────────────────

def resource_path(relative_path: str) -> str:
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)

# ── Warm Clinical Palette ─────────────────────────────────────────────────────

CP = {
    "bg":         "#F9F5F0",
    "panel":      "#FFFFFF",
    "card":       "#FEF9F4",
    "header_bg":  "#005EB8",
    "header2":    "#E8F4FD",
    "accent":     "#005EB8",
    "accent2":    "#41B6E6",
    "success":    "#007F3B",
    "danger":     "#DA291C",
    "warn":       "#FFB81C",
    "gold":       "#F0A500",
    "purple":     "#7B4F9E",
    "teal":       "#00A499",
    "text":       "#212B32",
    "text2":      "#425563",
    "muted":      "#768692",
    "white":      "#FFFFFF",
    "border":     "#D8E5F0",
    "border2":    "#E8EDEE",
    "chart1":     "#005EB8",
    "chart2":     "#007F3B",
    "chart3":     "#DA291C",
    "chart4":     "#7B4F9E",
    "chart5":     "#00A499",
    "chart6":     "#FFB81C",
    "chart7":     "#41B6E6",
    "chart8":     "#F0A500",
}

CHART_COLORS = [CP["chart1"], CP["chart2"], CP["chart3"], CP["chart4"],
                CP["chart5"], CP["chart6"], CP["chart7"], CP["chart8"]]

def clinical_fig(figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CP["bg"])
    ax.set_facecolor(CP["panel"])
    ax.spines[["top","right"]].set_visible(False)
    ax.tick_params(colors=CP["text2"])
    ax.xaxis.label.set_color(CP["text"])
    ax.yaxis.label.set_color(CP["text"])
    ax.title.set_color(CP["text"])
    return fig, ax

def _font(size=10, weight="normal"):
    import platform
    family = "Segoe UI" if platform.system() == "Windows" else "Helvetica"
    return (family, size, weight)

# ── ttk Style setup ───────────────────────────────────────────────────────────

def setup_styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=CP["bg"], foreground=CP["text"],
                    font=_font(10))
    style.configure("TFrame",       background=CP["bg"])
    style.configure("Card.TFrame",  background=CP["card"],
                    relief="flat", borderwidth=1)
    style.configure("Panel.TFrame", background=CP["panel"])
    style.configure("TLabel",       background=CP["bg"], foreground=CP["text"])
    style.configure("Header.TLabel", background=CP["header_bg"], foreground=CP["white"],
                    font=_font(13, "bold"), padding=(12,8))
    style.configure("Sub.TLabel",   background=CP["header2"], foreground=CP["accent"],
                    font=_font(9), padding=(6,3))
    style.configure("Card.TLabel",  background=CP["card"], foreground=CP["text"])
    style.configure("Muted.TLabel", background=CP["bg"], foreground=CP["muted"],
                    font=_font(9))
    style.configure("TButton",      background=CP["accent"], foreground=CP["white"],
                    font=_font(10,"bold"), padding=(10,5), relief="flat")
    style.map("TButton",
              background=[("active", CP["accent2"]), ("disabled", CP["muted"])],
              foreground=[("disabled", CP["border"])])
    style.configure("Success.TButton", background=CP["success"])
    style.configure("Danger.TButton",  background=CP["danger"])
    style.configure("Warn.TButton",    background=CP["warn"], foreground=CP["text"])
    style.configure("TNotebook",       background=CP["bg"], tabmargins=[2,4,2,0])
    style.configure("TNotebook.Tab",   background=CP["header2"], foreground=CP["accent"],
                    font=_font(10,"bold"), padding=[12,6])
    style.map("TNotebook.Tab",
              background=[("selected", CP["accent"]), ("active", CP["accent2"])],
              foreground=[("selected", CP["white"]), ("active", CP["white"])])
    style.configure("TCheckbutton", background=CP["bg"], foreground=CP["text"])
    style.configure("TRadiobutton", background=CP["bg"], foreground=CP["text"])
    style.configure("Horizontal.TProgressbar",
                    troughcolor=CP["border"], background=CP["accent"],
                    thickness=12)
    style.configure("TCombobox",    fieldbackground=CP["panel"],
                    background=CP["panel"], foreground=CP["text"])
    style.configure("TSpinbox",     fieldbackground=CP["panel"])
    style.configure("TScrollbar",   background=CP["border2"],
                    troughcolor=CP["bg"], arrowcolor=CP["text2"])

# ── Status bar ────────────────────────────────────────────────────────────────

class StatusBar(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, style="TFrame")
        self.configure(style="TFrame")
        inner = tk.Frame(self, bg=CP["accent"], height=32)
        inner.pack(fill="x", expand=True)
        self._dot  = tk.Label(inner, text="🟢", bg=CP["accent"], fg=CP["white"],
                               font=_font(11))
        self._dot.pack(side="left", padx=(10,4))
        self._msg  = tk.Label(inner, text="Ready", bg=CP["accent"], fg=CP["white"],
                               font=_font(10), anchor="w")
        self._msg.pack(side="left", fill="x", expand=True)
        self._credit = tk.Label(inner,
            text="Paul Obiorah B01802930 | UWS | MSc IT & Data Analytics | March 2026",
            bg=CP["accent"], fg=CP["header2"], font=_font(8))
        self._credit.pack(side="right", padx=10)

    def set(self, msg: str, state: str = "ready"):
        dots = {"ready":"🟢","processing":"🟡","error":"🔴"}
        self._dot.configure(text=dots.get(state, "🟢"))
        self._msg.configure(text=msg)

# ── Scrolled log ──────────────────────────────────────────────────────────────

class ScrolledLog(tk.Frame):
    def __init__(self, parent, height=8):
        super().__init__(parent, bg=CP["panel"])
        sb = ttk.Scrollbar(self, orient="vertical")
        self._txt = tk.Text(self, height=height, bg=CP["panel"], fg=CP["text"],
                             font=("Courier New", 9), relief="flat",
                             yscrollcommand=sb.set, wrap="word")
        sb.configure(command=self._txt.yview)
        self._txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    def append(self, msg: str):
        self._txt.configure(state="normal")
        self._txt.insert("end", msg + "\n")
        self._txt.see("end")
        self._txt.configure(state="disabled")

    def clear(self):
        self._txt.configure(state="normal")
        self._txt.delete("1.0", "end")
        self._txt.configure(state="disabled")

# ── Main Application ──────────────────────────────────────────────────────────

class NHSForecasterApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NHS A&E Forecasting System — CNN-LSTM Hybrid | Paul Obiorah B01802930 | UWS")
        self.configure(bg=CP["bg"])
        self.geometry("1280x820")
        self.minsize(1024, 700)

        setup_styles(self)
        self._init_state()
        self._build_header()
        self._build_notebook()
        self._build_status()
        self.status.set("Ready — load your dataset to begin")

    def _init_state(self):
        self.loader      = None
        self.df_raw      = None
        self.df_features = None
        self.X_seq       = None
        self.y_seq       = None
        self.baseline_mgr= None
        self.cnn_model   = None
        self.predictions : dict = {}
        self.train_results: dict = {}

    # ── Header ────────────────────────────────────────────────────────────────

    def _build_header(self):
        hdr = tk.Frame(self, bg=CP["header_bg"], height=54)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="🏥  NHS A&E Forecasting System",
                 bg=CP["header_bg"], fg=CP["white"],
                 font=_font(15,"bold")).pack(side="left", padx=14, pady=10)
        tk.Label(hdr, text="Hybrid CNN-LSTM | Ambulance Arrivals & Handover Delay Prediction",
                 bg=CP["header_bg"], fg=CP["header2"],
                 font=_font(9)).pack(side="left", padx=6)
        tk.Label(hdr, text="Paul Obiorah B01802930 | UWS",
                 bg=CP["header_bg"], fg=CP["accent2"],
                 font=_font(9)).pack(side="right", padx=14)

    # ── Notebook ──────────────────────────────────────────────────────────────

    def _build_notebook(self):
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(4,0))

        self.tab_loader   = ttk.Frame(self.nb, style="TFrame")
        self.tab_feat     = ttk.Frame(self.nb, style="TFrame")
        self.tab_train    = ttk.Frame(self.nb, style="TFrame")
        self.tab_charts   = ttk.Frame(self.nb, style="TFrame")
        self.tab_ablation = ttk.Frame(self.nb, style="TFrame")
        self.tab_bench    = ttk.Frame(self.nb, style="TFrame")
        self.tab_predict  = ttk.Frame(self.nb, style="TFrame")

        self.nb.add(self.tab_loader,   text="📂  Data Loader")
        self.nb.add(self.tab_feat,     text="⚙️  Feature Eng.")
        self.nb.add(self.tab_train,    text="🤖  Train Models")
        self.nb.add(self.tab_charts,   text="📊  Charts")
        self.nb.add(self.tab_ablation, text="🔬  Ablation Study")
        self.nb.add(self.tab_bench,    text="⚡  Scalability")
        self.nb.add(self.tab_predict,  text="🔮  Live Prediction")

        self._build_tab_loader()
        self._build_tab_features()
        self._build_tab_train()
        self._build_tab_charts()
        self._build_tab_ablation()
        self._build_tab_bench()
        self._build_tab_predict()

    def _build_status(self):
        self.status = StatusBar(self)
        self.status.pack(fill="x", side="bottom")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — Data Loader
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_loader(self):
        p = self.tab_loader
        # Buttons row
        btn_row = ttk.Frame(p)
        btn_row.pack(fill="x", padx=14, pady=10)
        ttk.Button(btn_row, text="📂  Load Files (.csv/.xlsx/.json)",
                   command=self._load_files).pack(side="left", padx=4)
        ttk.Button(btn_row, text="🗂  Load Folder",
                   command=self._load_folder).pack(side="left", padx=4)
        ttk.Button(btn_row, text="📦  Load ZIP Archive",
                   command=self._load_zip).pack(side="left", padx=4)
        ttk.Button(btn_row, text="📋  Export Merged CSV",
                   style="Success.TButton",
                   command=self._export_merged).pack(side="right", padx=4)

        # Progress
        self._load_progress = ttk.Progressbar(p, mode="indeterminate",
                                               style="Horizontal.TProgressbar")
        self._load_progress.pack(fill="x", padx=14)

        # Info panels
        info_row = ttk.Frame(p)
        info_row.pack(fill="both", expand=True, padx=14, pady=8)

        # Table detection
        left = ttk.LabelFrame(info_row, text="  Table Detection",
                               padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0,6))
        self._table_tree = ttk.Treeview(left, columns=("rows","match"),
                                         show="headings", height=8)
        self._table_tree.heading("rows",  text="Rows")
        self._table_tree.heading("match", text="Schema Match")
        self._table_tree.column("rows",  width=80, anchor="center")
        self._table_tree.column("match", width=100, anchor="center")
        self._table_tree.pack(fill="both", expand=True)

        # Derived targets
        right = ttk.LabelFrame(info_row, text="  Derived Proxy Targets", padding=8)
        right.pack(side="left", fill="both", expand=True)
        self._tgt_tree = ttk.Treeview(right, columns=("min","mean","max"),
                                       show="headings", height=8)
        for col in ("min","mean","max"):
            self._tgt_tree.heading(col, text=col.title())
            self._tgt_tree.column(col, width=80, anchor="center")
        self._tgt_tree.pack(fill="both", expand=True)

        # Log
        ttk.Label(p, text="Load Log", style="Sub.TLabel").pack(fill="x", padx=14)
        self._load_log = ScrolledLog(p, height=7)
        self._load_log.pack(fill="both", expand=True, padx=14, pady=(0,6))

    def _load_files(self):
        paths = filedialog.askopenfilenames(
            filetypes=[("Data files","*.csv *.xlsx *.xls *.json")])
        if paths:
            self._run_load(list(paths))

    def _load_folder(self):
        folder = filedialog.askdirectory()
        if folder:
            self._run_load(folder)

    def _load_zip(self):
        path = filedialog.askopenfilename(filetypes=[("ZIP files","*.zip")])
        if path:
            self._run_load(path)

    def _run_load(self, source):
        self._load_progress.start(12)
        self.status.set("Loading data…", "processing")
        self._load_log.clear()

        def task():
            try:
                from pipeline import DataLoader
                self.loader = DataLoader()
                self._load_log.append(f"Source: {source}")
                df = self.loader.load(source)
                self.df_raw = df
                report = self.loader.report
                self.after(0, lambda: self._on_load_done(report))
            except Exception:
                err = traceback.format_exc()
                self.after(0, lambda: self._load_log.append(f"ERROR:\n{err}"))
                self.after(0, lambda: self.status.set("Load failed", "error"))
            finally:
                self.after(0, self._load_progress.stop)

        threading.Thread(target=task, daemon=True).start()

    def _on_load_done(self, report):
        for k, v in report.get("rows_per_table", {}).items():
            self._table_tree.insert("", "end", values=(f"{v:,}", "✅"))
            self._table_tree.item(
                self._table_tree.get_children()[-1], text=k)
        for iid in self._table_tree.get_children():
            pass   # headings already set

        for tgt, stats in report.get("derived_target_stats",{}).items():
            self._tgt_tree.insert("", "end", iid=tgt, text=tgt,
                                  values=(stats.get("min","—"),
                                          stats.get("mean","—"),
                                          stats.get("max","—")))
        self._load_log.append(f"✅ Loaded {report.get('master_shape')} master DataFrame")
        self._load_log.append(json.dumps(report.get("null_pct",{}), indent=2))
        self.status.set(f"Data loaded: {self.df_raw.shape[0]:,} rows × {self.df_raw.shape[1]} cols")

    def _export_merged(self):
        if self.df_raw is None:
            messagebox.showwarning("No data", "Load a dataset first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV","*.csv")])
        if path:
            self.df_raw.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved → {path}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — Feature Engineering
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_features(self):
        p = self.tab_feat
        ctrl = ttk.LabelFrame(p, text="  Feature Groups", padding=10)
        ctrl.pack(fill="x", padx=14, pady=8)

        self._feat_vars = {}
        groups = [("temporal","Temporal (day, month, season, bank holiday)"),
                  ("lag",     "Lag Variables (1d, 7d, 14d)"),
                  ("rolling", "Rolling Statistics (7/14/28-day)"),
                  ("capacity","Capacity / Throughput Features"),
                  ("weather", "Weather Placeholders"),
                  ("traffic", "Traffic Placeholders")]
        for i, (key, label) in enumerate(groups):
            v = tk.BooleanVar(value=True)
            self._feat_vars[key] = v
            ttk.Checkbutton(ctrl, text=label, variable=v).grid(
                row=i//2, column=i%2, sticky="w", padx=10, pady=2)

        wrow = ttk.Frame(p)
        wrow.pack(fill="x", padx=14)
        ttk.Label(wrow, text="Lookback Window:").pack(side="left")
        self._window_var = tk.StringVar(value="14")
        for w in ["14","28","Both"]:
            ttk.Radiobutton(wrow, text=f"{w}-day", variable=self._window_var,
                            value=w).pack(side="left", padx=6)

        ttk.Button(p, text="▶  Run Feature Engineering",
                   command=self._run_feat_eng).pack(padx=14, pady=6, anchor="w")

        self._feat_log = ScrolledLog(p, height=6)
        self._feat_log.pack(fill="both", expand=True, padx=14, pady=(0,4))

        ttk.Button(p, text="📋  Export Feature Matrix CSV",
                   style="Success.TButton",
                   command=self._export_features).pack(padx=14, pady=4, anchor="w")

    def _run_feat_eng(self):
        if self.df_raw is None:
            messagebox.showwarning("No data","Load a dataset first."); return
        self.status.set("Engineering features…","processing")
        self._feat_log.clear()

        def task():
            try:
                from pipeline import FeatureEngineer
                w = self._window_var.get()
                lookback = 14 if w in ("14","Both") else 28
                fe = FeatureEngineer(lookback_days=lookback)
                df_f = fe.engineer(
                    self.df_raw,
                    include_temporal=self._feat_vars["temporal"].get(),
                    include_lag     =self._feat_vars["lag"].get(),
                    include_rolling =self._feat_vars["rolling"].get(),
                    include_capacity=self._feat_vars["capacity"].get(),
                    include_weather =self._feat_vars["weather"].get(),
                    include_traffic =self._feat_vars["traffic"].get(),
                )
                X, y = fe.build_sequences(df_f)
                self.df_features = df_f
                self.X_seq = X
                self.y_seq = y
                self._fe = fe
                msg = (f"✅ Feature matrix: {df_f.shape} | "
                       f"Sequences X={X.shape} y={y.shape}")
                self.after(0, lambda: self._feat_log.append(msg))
                self.after(0, lambda: self.status.set(msg))
            except Exception:
                err = traceback.format_exc()
                self.after(0, lambda: self._feat_log.append(f"ERROR:\n{err}"))
                self.after(0, lambda: self.status.set("Feature engineering failed","error"))

        threading.Thread(target=task, daemon=True).start()

    def _export_features(self):
        if self.df_features is None:
            messagebox.showwarning("No features","Run feature engineering first."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV","*.csv")])
        if path:
            self.df_features.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved → {path}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — Train Models
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_train(self):
        p = self.tab_train
        top = ttk.Frame(p)
        top.pack(fill="x", padx=14, pady=8)

        # Baselines
        bl_frm = ttk.LabelFrame(top, text="  Baseline Models", padding=8)
        bl_frm.pack(side="left", fill="both", expand=True, padx=(0,6))
        self._bl_arima = tk.BooleanVar(value=True)
        self._bl_rf    = tk.BooleanVar(value=True)
        self._bl_xgb   = tk.BooleanVar(value=True)
        for var, lbl in [(self._bl_arima,"ARIMA"),(self._bl_rf,"Random Forest"),
                         (self._bl_xgb,"XGBoost")]:
            ttk.Checkbutton(bl_frm, text=lbl, variable=var).pack(anchor="w")

        # CNN-LSTM config
        nn_frm = ttk.LabelFrame(top, text="  CNN-LSTM Architecture", padding=8)
        nn_frm.pack(side="left", fill="both", expand=True, padx=(0,6))
        self._arch_var = tk.StringVar(value="CNN_LSTM")
        for cfg in ["CNN_ONLY","LSTM_ONLY","CNN_LSTM","CNN_LSTM_ATTENTION"]:
            ttk.Radiobutton(nn_frm, text=cfg.replace("_"," "),
                            variable=self._arch_var, value=cfg).pack(anchor="w")
        self._bidir_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(nn_frm, text="Bidirectional LSTM",
                        variable=self._bidir_var).pack(anchor="w", pady=4)

        # Epochs / batch
        hp_frm = ttk.LabelFrame(top, text="  Hyperparameters", padding=8)
        hp_frm.pack(side="left", fill="both", expand=True)
        ttk.Label(hp_frm, text="Epochs:").pack(anchor="w")
        self._epochs_var = tk.IntVar(value=50)
        ttk.Scale(hp_frm, from_=10, to=200, variable=self._epochs_var,
                  orient="horizontal", length=140).pack(anchor="w")
        self._epochs_lbl = ttk.Label(hp_frm, textvariable=self._epochs_var,
                                      style="Muted.TLabel")
        self._epochs_lbl.pack(anchor="w")
        ttk.Label(hp_frm, text="Batch Size:").pack(anchor="w", pady=(6,0))
        self._batch_var = tk.StringVar(value="32")
        ttk.Combobox(hp_frm, textvariable=self._batch_var,
                     values=["16","32","64"], width=8).pack(anchor="w")

        ttk.Button(p, text="▶  Train All Selected",
                   command=self._train_all).pack(padx=14, pady=6, anchor="w")

        self._train_log = ScrolledLog(p, height=7)
        self._train_log.pack(fill="both", expand=True, padx=14)

        # Results table
        res_frm = ttk.LabelFrame(p, text="  Results", padding=6)
        res_frm.pack(fill="x", padx=14, pady=6)
        cols = ("model","target","MAE","RMSE","MAPE","R2")
        self._res_tree = ttk.Treeview(res_frm, columns=cols,
                                       show="headings", height=5)
        for c in cols:
            self._res_tree.heading(c, text=c)
            self._res_tree.column(c, width=90, anchor="center")
        self._res_tree.pack(fill="x")

        btn_row = ttk.Frame(p)
        btn_row.pack(fill="x", padx=14, pady=4)
        ttk.Button(btn_row, text="💾  Save Best Model",
                   style="Success.TButton",
                   command=self._save_model).pack(side="left", padx=4)
        ttk.Button(btn_row, text="📊  Export Results JSON",
                   command=self._export_results).pack(side="left", padx=4)

    def _train_all(self):
        if self.X_seq is None:
            messagebox.showwarning("No features","Run Feature Engineering first."); return
        self.status.set("Training models…","processing")
        self._train_log.clear()
        for item in self._res_tree.get_children():
            self._res_tree.delete(item)

        def task():
            try:
                from pipeline import BaselineModelManager, HybridCNNLSTM, TARGET_COLS
                n = len(self.X_seq)
                n_tr = int(n * 0.70)
                n_va = int(n * 0.15)
                X_tr = self.X_seq[:n_tr]
                y_tr = self.y_seq[:n_tr]
                X_va = self.X_seq[n_tr:n_tr+n_va]
                y_va = self.y_seq[n_tr:n_tr+n_va]
                X_te = self.X_seq[n_tr+n_va:]
                y_te = self.y_seq[n_tr+n_va:]

                self.train_results = {}

                # Baselines
                if any([self._bl_arima.get(), self._bl_rf.get(), self._bl_xgb.get()]):
                    self.after(0, lambda: self._train_log.append("Training baselines…"))
                    mgr = BaselineModelManager()
                    if self.df_features is not None:
                        from pipeline import FEATURE_COLS
                        mgr.fit_all(self.df_features, FEATURE_COLS)
                        for tgt, models in mgr.results.items():
                            for mname, m in models.items():
                                self.train_results.setdefault(mname, {})[tgt] = m
                                self.after(0, lambda mname=mname, tgt=tgt, m=m:
                                    self._res_tree.insert("","end",
                                        values=(mname, tgt, m.get("MAE","—"),
                                                m.get("RMSE","—"), m.get("MAPE","—"),
                                                m.get("R2","—"))))
                        self.baseline_mgr = mgr

                # CNN-LSTM
                cfg   = self._arch_var.get()
                bidir = self._bidir_var.get()
                ep    = self._epochs_var.get()
                bs    = int(self._batch_var.get())
                self.after(0, lambda: self._train_log.append(
                    f"Training CNN-LSTM [{cfg}] epochs={ep} batch={bs}…"))
                model = HybridCNNLSTM(config=cfg, bidirectional=bidir,
                                      epochs=ep, batch_size=bs,
                                      n_targets=y_tr.shape[1])

                # verbose=0 in pipeline.py.fit() avoids sys.stdout=None crash in daemon threads.
                # We log epoch results via the history object instead.
                history = model.fit(X_tr, y_tr, X_va, y_va)
                if history is not None:
                    hist_dict = history.history
                    n_epochs  = len(hist_dict.get("loss", []))
                    step      = max(1, n_epochs // 10)   # log ~10 lines max
                    for ep_i in range(0, n_epochs, step):
                        loss     = hist_dict["loss"][ep_i]
                        val_loss = hist_dict.get("val_loss", [None]*n_epochs)[ep_i]
                        msg = (f"Epoch {ep_i+1}/{n_epochs} — "
                               f"loss: {loss:.4f}"
                               + (f"  val_loss: {val_loss:.4f}" if val_loss is not None else ""))
                        self.after(0, lambda m=msg: self._train_log.append(m))

                ev = model.evaluate(X_te, y_te)
                self.cnn_model = model
                # Store predictions for evaluator
                self.predictions = {"CNN_LSTM": model.predict(X_te)}

                from pipeline import TARGET_COLS as TC
                for tgt, m in ev.items():
                    m2 = m
                    self.train_results.setdefault("CNN_LSTM",{})[tgt] = m2
                    self.after(0, lambda tgt=tgt, m2=m2:
                        self._res_tree.insert("","end",
                            values=("CNN_LSTM", tgt, m2.get("MAE","—"),
                                    m2.get("RMSE","—"), m2.get("MAPE","—"),
                                    m2.get("R2","—"))))

                self.after(0, lambda: self.status.set("Training complete ✅"))
                self.after(0, lambda: self._train_log.append("✅ Training complete"))

            except Exception:
                err = traceback.format_exc()
                self.after(0, lambda: self._train_log.append(f"ERROR:\n{err}"))
                self.after(0, lambda: self.status.set("Training failed","error"))

        threading.Thread(target=task, daemon=True).start()

    def _save_model(self):
        if self.cnn_model is None:
            messagebox.showwarning("No model","Train models first."); return
        path = filedialog.asksaveasfilename(defaultextension=".h5",
                                            filetypes=[("Keras","*.h5")])
        if path:
            self.cnn_model.save(path)
            messagebox.showinfo("Saved", f"Model saved → {path}")

    def _export_results(self):
        if not self.train_results:
            messagebox.showwarning("No results","Train models first."); return
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON","*.json")])
        if path:
            with open(path,"w") as f:
                json.dump(self.train_results, f, indent=2, default=str)
            messagebox.showinfo("Exported", f"Saved → {path}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — Charts (9 visualisations)
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_charts(self):
        p = self.tab_charts
        ttk.Button(p, text="🔄  Refresh All Charts",
                   command=self._refresh_charts).pack(padx=14, pady=6, anchor="w")

        canvas_outer = tk.Canvas(p, bg=CP["bg"], highlightthickness=0)
        vsb = ttk.Scrollbar(p, orient="vertical", command=canvas_outer.yview)
        canvas_outer.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        canvas_outer.pack(fill="both", expand=True, padx=8)

        self._chart_frame = ttk.Frame(canvas_outer, style="TFrame")
        self._chart_win   = canvas_outer.create_window((0,0), window=self._chart_frame,
                                                         anchor="nw")
        self._chart_frame.bind("<Configure>",
            lambda e: canvas_outer.configure(
                scrollregion=canvas_outer.bbox("all"),
                width=e.width))
        canvas_outer.bind("<Configure>",
            lambda e: canvas_outer.itemconfig(self._chart_win, width=e.width))
        self._chart_canvases = []

    def _refresh_charts(self):
        for widget in self._chart_frame.winfo_children():
            widget.destroy()
        self._chart_canvases.clear()
        self._draw_all_charts()

    def _draw_all_charts(self):
        if self.df_features is None and self.train_results == {}:
            messagebox.showinfo("No data","Load data and train models first.")
            return
        titles = [
            "1. Model Comparison — MAE/RMSE/MAPE",
            "2. ROC / PR Curve (High-Demand Classification)",
            "3. Actual vs Predicted — ED Arrivals",
            "4. Actual vs Predicted — Handover Delay",
            "5. Residual Distribution Histograms",
            "6. K-Fold CV Box Plot",
            "7. Feature Importance (Top 20)",
            "8. Rolling Demand Timeline",
            "9. Directional Bias Heatmap",
        ]
        for idx, title in enumerate(titles):
            row_frame = ttk.LabelFrame(self._chart_frame,
                                        text=f"  {title}", padding=4)
            row_frame.pack(fill="x", padx=8, pady=6)
            fig = self._make_chart(idx)
            canvas = FigureCanvasTkAgg(fig, master=row_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="x", expand=True)
            self._chart_canvases.append(canvas)
            plt.close(fig)

    def _make_chart(self, idx):
        from pipeline import TARGET_COLS
        if idx == 0:
            return self._chart_model_comparison()
        elif idx == 1:
            return self._chart_roc_pr()
        elif idx == 2:
            return self._chart_actual_pred("daily_arrivals")
        elif idx == 3:
            return self._chart_actual_pred("mean_ed_wait_minutes")
        elif idx == 4:
            return self._chart_residuals()
        elif idx == 5:
            return self._chart_cv_boxplot()
        elif idx == 6:
            return self._chart_feature_importance()
        elif idx == 7:
            return self._chart_rolling_demand()
        elif idx == 8:
            return self._chart_bias_heatmap()
        return clinical_fig()[0]

    def _chart_model_comparison(self):
        fig, ax = clinical_fig(figsize=(10, 4))
        if not self.train_results:
            ax.text(0.5, 0.5, "No results yet", ha="center", va="center",
                    transform=ax.transAxes, color=CP["muted"])
            return fig
        models, maes, rmses, mapes = [], [], [], []
        for mname, tdict in self.train_results.items():
            for tgt, m in tdict.items():
                models.append(f"{mname}\n{tgt}")
                maes.append(m.get("MAE", 0) or 0)
                rmses.append(m.get("RMSE", 0) or 0)
                mapes.append(m.get("MAPE", 0) or 0)
        x = np.arange(len(models))
        w = 0.25
        ax.bar(x - w, maes,  w, label="MAE",  color=CP["chart1"])
        ax.bar(x,     rmses, w, label="RMSE", color=CP["chart2"])
        ax.bar(x + w, mapes, w, label="MAPE", color=CP["chart3"])
        ax.set_xticks(x); ax.set_xticklabels(models, fontsize=7, rotation=15)
        ax.legend(); ax.set_title("Model Comparison — MAE / RMSE / MAPE", color=CP["text"])
        return fig

    def _chart_roc_pr(self):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.patch.set_facecolor(CP["bg"])
        for ax in axes:
            ax.set_facecolor(CP["panel"])
            ax.spines[["top","right"]].set_visible(False)

        if self.y_seq is not None and self.cnn_model is not None:
            from sklearn.metrics import roc_curve, precision_recall_curve, auc
            n = len(self.X_seq)
            X_te = self.X_seq[int(n*0.85):]
            y_te = self.y_seq[int(n*0.85):]
            preds = self.cnn_model.predict(X_te)
            thresh = np.percentile(y_te[:,0], 90)
            y_bin = (y_te[:,0] >= thresh).astype(int)
            y_sc  = (preds[:,0] - preds[:,0].min()) / (preds[:,0].ptp() + 1e-8)
            fpr, tpr, _ = roc_curve(y_bin, y_sc)
            roc_auc = auc(fpr, tpr)
            axes[0].plot(fpr, tpr, color=CP["chart1"], lw=2, label=f"AUC={roc_auc:.3f}")
            axes[0].plot([0,1],[0,1],"--", color=CP["muted"])
            axes[0].set_title("ROC Curve", color=CP["text"])
            axes[0].legend()
            prec, rec, _ = precision_recall_curve(y_bin, y_sc)
            axes[1].plot(rec, prec, color=CP["chart2"], lw=2)
            axes[1].set_title("Precision-Recall Curve", color=CP["text"])
        else:
            for ax in axes:
                ax.text(0.5,0.5,"Train model first",ha="center",va="center",
                        transform=ax.transAxes,color=CP["muted"])
        return fig

    def _chart_actual_pred(self, tgt):
        fig, ax = clinical_fig(figsize=(10, 3.5))
        idx = ["daily_arrivals","mean_ed_wait_minutes","icu_handover_delay_minutes"].index(tgt) \
              if tgt in ["daily_arrivals","mean_ed_wait_minutes","icu_handover_delay_minutes"] else 0
        if self.y_seq is not None and self.cnn_model is not None:
            n   = len(self.X_seq)
            X_te = self.X_seq[int(n*0.85):]
            y_te = self.y_seq[int(n*0.85):, idx]
            preds= self.cnn_model.predict(X_te)[:,idx]
            ax.plot(y_te,  label="Actual",    color=CP["chart1"], lw=1.5)
            ax.plot(preds, label="Predicted", color=CP["chart3"], lw=1.5, linestyle="--")
            ax.legend(); ax.set_title(f"Actual vs Predicted — {tgt}", color=CP["text"])
        else:
            ax.text(0.5,0.5,"Train model first",ha="center",va="center",
                    transform=ax.transAxes,color=CP["muted"])
        return fig

    def _chart_residuals(self):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        fig.patch.set_facecolor(CP["bg"])
        tgts = ["daily_arrivals","mean_ed_wait_minutes","icu_handover_delay_minutes"]
        if self.y_seq is not None and self.cnn_model is not None:
            n   = len(self.X_seq)
            X_te = self.X_seq[int(n*0.85):]
            y_te = self.y_seq[int(n*0.85):]
            preds= self.cnn_model.predict(X_te)
            for i, (ax, tgt) in enumerate(zip(axes, tgts)):
                ax.set_facecolor(CP["panel"])
                ax.spines[["top","right"]].set_visible(False)
                res = y_te[:,i] - preds[:,i]
                ax.hist(res, bins=20, color=CHART_COLORS[i], edgecolor=CP["white"], alpha=0.85)
                ax.axvline(0, color=CP["danger"], lw=1.5, linestyle="--")
                ax.set_title(tgt.replace("_"," "), fontsize=8, color=CP["text"])
        else:
            for ax in axes:
                ax.set_facecolor(CP["panel"])
                ax.text(0.5,0.5,"Train model first",ha="center",va="center",
                        transform=ax.transAxes,color=CP["muted"])
        fig.tight_layout()
        return fig

    def _chart_cv_boxplot(self):
        fig, ax = clinical_fig(figsize=(8, 4))
        ax.text(0.5, 0.5, "Run cross-validation to populate",
                ha="center", va="center", transform=ax.transAxes, color=CP["muted"])
        return fig

    def _chart_feature_importance(self):
        fig, ax = clinical_fig(figsize=(10, 4.5))
        if self.baseline_mgr and self.baseline_mgr.results:
            # Use first target RF importances
            first_tgt = list(self.baseline_mgr.results.keys())[0]
            rf_res = self.baseline_mgr.results[first_tgt].get("RandomForest",{})
            fi = rf_res.get("feature_importances",{})
            if fi:
                items = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:20]
                feats, vals = zip(*items)
                colors = [CHART_COLORS[i % len(CHART_COLORS)] for i in range(len(feats))]
                ax.barh(feats, vals, color=colors)
                ax.set_title("Feature Importance (Random Forest) — Top 20", color=CP["text"])
                ax.invert_yaxis()
                return fig
        ax.text(0.5,0.5,"Train Random Forest to see importances",
                ha="center",va="center",transform=ax.transAxes,color=CP["muted"])
        return fig

    def _chart_rolling_demand(self):
        fig, ax = clinical_fig(figsize=(10, 3.5))
        if self.df_features is not None and "daily_arrivals" in self.df_features.columns:
            da = self.df_features["daily_arrivals"].fillna(0)
            ax.fill_between(range(len(da)), da, alpha=0.25, color=CP["chart1"])
            ax.plot(da, color=CP["chart1"], lw=1.5, label="Daily Arrivals")
            ma7 = da.rolling(7, min_periods=1).mean()
            ax.plot(ma7, color=CP["chart3"], lw=2, linestyle="--", label="7-day MA")
            thresh = np.percentile(da.dropna(), 90)
            ax.axhline(thresh, color=CP["danger"], lw=1.5,
                       linestyle=":", label=f"90th pct threshold ({thresh:.1f})")
            ax.legend(); ax.set_title("Rolling Demand Timeline — ED Arrivals", color=CP["text"])
        else:
            ax.text(0.5,0.5,"Load data first",ha="center",va="center",
                    transform=ax.transAxes,color=CP["muted"])
        return fig

    def _chart_bias_heatmap(self):
        fig, ax = clinical_fig(figsize=(9, 4))
        if self.y_seq is not None and self.cnn_model is not None:
            n   = len(self.X_seq)
            X_te = self.X_seq[int(n*0.85):]
            y_te = self.y_seq[int(n*0.85):, 0]
            preds = self.cnn_model.predict(X_te)[:,0]
            residuals = preds - y_te
            sc = ax.scatter(y_te, preds, c=residuals, cmap="RdYlGn_r",
                            alpha=0.6, s=20)
            plt.colorbar(sc, ax=ax, label="Residual")
            lo = min(y_te.min(), preds.min())
            hi = max(y_te.max(), preds.max())
            ax.plot([lo,hi],[lo,hi],"--", color=CP["muted"], lw=1)
            ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
            ax.set_title("Directional Bias — ED Arrivals", color=CP["text"])
        else:
            ax.text(0.5,0.5,"Train model first",ha="center",va="center",
                    transform=ax.transAxes,color=CP["muted"])
        return fig

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — Ablation Study
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_ablation(self):
        p = self.tab_ablation
        ttk.Label(p,
            text="Compare CNN_ONLY / LSTM_ONLY / CNN_LSTM / CNN_LSTM_ATTENTION on held-out test set.",
            style="Sub.TLabel").pack(fill="x", padx=14, pady=4)
        ttk.Button(p, text="▶  Run Ablation Study",
                   command=self._run_ablation).pack(padx=14, pady=8, anchor="w")

        self._abl_tree = ttk.Treeview(p,
            columns=("config","daily_MAE","wait_MAE","icu_MAE"),
            show="headings", height=6)
        for col, w in [("config",180),("daily_MAE",110),("wait_MAE",110),("icu_MAE",110)]:
            self._abl_tree.heading(col, text=col)
            self._abl_tree.column(col, width=w, anchor="center")
        self._abl_tree.pack(fill="x", padx=14, pady=4)

        self._abl_log = ScrolledLog(p, height=6)
        self._abl_log.pack(fill="both", expand=True, padx=14)

        ttk.Button(p, text="📋  Export Ablation Results CSV",
                   style="Success.TButton",
                   command=self._export_ablation).pack(padx=14, pady=4, anchor="w")
        self._ablation_results = []

    def _run_ablation(self):
        if self.X_seq is None:
            messagebox.showwarning("No sequences","Run Feature Engineering first."); return
        self.status.set("Running ablation study…","processing")
        for item in self._abl_tree.get_children():
            self._abl_tree.delete(item)
        self._abl_log.clear()
        self._ablation_results = []

        def task():
            from pipeline import HybridCNNLSTM
            n  = len(self.X_seq)
            X_tr = self.X_seq[:int(n*0.70)]
            y_tr = self.y_seq[:int(n*0.70)]
            X_te = self.X_seq[int(n*0.85):]
            y_te = self.y_seq[int(n*0.85):]
            configs = ["CNN_ONLY","LSTM_ONLY","CNN_LSTM","CNN_LSTM_ATTENTION"]
            for cfg in configs:
                try:
                    self.after(0, lambda c=cfg: self._abl_log.append(f"Training {c}…"))
                    m = HybridCNNLSTM(config=cfg, epochs=30,
                                      batch_size=32, n_targets=y_tr.shape[1])
                    m.fit(X_tr, y_tr)
                    ev = m.evaluate(X_te, y_te)
                    from pipeline import TARGET_COLS
                    row = {"config": cfg}
                    tgts = TARGET_COLS[:y_te.shape[1]]
                    maes = [ev.get(t,{}).get("MAE","—") for t in tgts]
                    row.update({t: ev.get(t,{}).get("MAE","—") for t in tgts})
                    self._ablation_results.append(row)
                    vals = (cfg, *maes)
                    self.after(0, lambda v=vals: self._abl_tree.insert("","end",values=v))
                    self.after(0, lambda c=cfg, ev=ev: self._abl_log.append(
                        f"✅ {c}: {ev}"))
                except Exception:
                    err = traceback.format_exc()
                    self.after(0, lambda e=err: self._abl_log.append(f"ERROR: {e}"))
            self.after(0, lambda: self.status.set("Ablation study complete ✅"))

        threading.Thread(target=task, daemon=True).start()

    def _export_ablation(self):
        if not self._ablation_results:
            messagebox.showwarning("No results","Run ablation study first."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            filetypes=[("CSV","*.csv")])
        if path:
            pd.DataFrame(self._ablation_results).to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved → {path}")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6 — Scalability Benchmark
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_bench(self):
        p = self.tab_bench
        ttk.Button(p, text="▶  Run Benchmark",
                   command=self._run_benchmark).pack(padx=14, pady=8, anchor="w")
        self._bench_log = ScrolledLog(p, height=6)
        self._bench_log.pack(fill="x", padx=14)
        # Chart placeholder
        self._bench_chart_frame = ttk.Frame(p)
        self._bench_chart_frame.pack(fill="both", expand=True, padx=14, pady=6)
        # Summary cards
        self._bench_summary = ttk.Label(p, text="", style="Muted.TLabel")
        self._bench_summary.pack(padx=14, pady=4)

    def _run_benchmark(self):
        if self.df_raw is None or self.cnn_model is None:
            messagebox.showwarning("Not ready","Load data and train a model first."); return
        self.status.set("Running scalability benchmark…","processing")
        self._bench_log.clear()

        def task():
            try:
                from pipeline import ScalabilityBenchmark, FeatureEngineer
                fe = getattr(self, "_fe", FeatureEngineer(lookback_days=14))
                results = ScalabilityBenchmark(self.df_raw, fe, self.cnn_model)
                self.after(0, lambda: self._on_bench_done(results))
            except Exception:
                err = traceback.format_exc()
                self.after(0, lambda: self._bench_log.append(f"ERROR:\n{err}"))
                self.after(0, lambda: self.status.set("Benchmark failed","error"))

        threading.Thread(target=task, daemon=True).start()

    def _on_bench_done(self, results):
        for r in results:
            self._bench_log.append(
                f"{r['scale_pct']:>3}% | {r['n_rows']:>6} rows | "
                f"feat={r['feature_time_sec']:.3f}s | "
                f"inf={r['inference_time_sec']:.3f}s | "
                f"throughput={r['throughput_rows_per_sec']:.1f} rows/s")
        # Draw chart
        for w in self._bench_chart_frame.winfo_children():
            w.destroy()
        fig, ax1 = plt.subplots(figsize=(9, 3.5))
        fig.patch.set_facecolor(CP["bg"])
        ax1.set_facecolor(CP["panel"])
        ax2 = ax1.twinx()
        pcts = [r["scale_pct"] for r in results]
        infs = [r["inference_time_sec"] for r in results]
        thru = [r["throughput_rows_per_sec"] for r in results]
        ax1.plot(pcts, infs, "o-", color=CP["chart1"], lw=2, label="Inference Time (s)")
        ax2.plot(pcts, thru, "s--", color=CP["chart2"], lw=2, label="Throughput (rows/s)")
        ax1.set_xlabel("Scale (%)")
        ax1.set_ylabel("Inference Time (s)", color=CP["chart1"])
        ax2.set_ylabel("Throughput (rows/s)", color=CP["chart2"])
        ax1.set_title("Scalability Benchmark", color=CP["text"])
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1+lines2, labels1+labels2, loc="upper left")
        canvas = FigureCanvasTkAgg(fig, master=self._bench_chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        plt.close(fig)

        if results:
            max_tp = max(r["throughput_rows_per_sec"] for r in results)
            min_lat= min(r["inference_time_sec"] for r in results)
            est_1m = round(1_000_000 / max_tp / 60, 2)
            self._bench_summary.configure(
                text=(f"Max Throughput: {max_tp:.1f} rows/s  |  "
                      f"Min Latency: {min_lat:.4f}s  |  "
                      f"Est. time for 1M rows: {est_1m} min"))
        self.status.set("Benchmark complete ✅")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 7 — Live Prediction
    # ══════════════════════════════════════════════════════════════════════════

    def _build_tab_predict(self):
        p = self.tab_predict

        # ── Input form ────────────────────────────────────────────────────────
        form = ttk.LabelFrame(p, text="  Patient / Admission Context", padding=10)
        form.pack(fill="x", padx=14, pady=8)

        fields = [
            ("Date/Time",          "datetime", "2024-01-15 14:30"),
            ("Admission Type",     "text",     "EMERGENCY"),
            ("Admission Source",   "text",     "EMERGENCY ROOM"),
            ("Age",                "text",     "58"),
            ("Gender",             "text",     "M"),
            ("Day of Week",        "text",     "0"),
            ("Temperature (°C)",   "text",     ""),
            ("Precipitation (mm)", "text",     ""),
            ("Traffic Index",      "text",     ""),
            ("Rolling 7d Arrivals","text",     ""),
            ("Rolling 7d Wait",    "text",     ""),
            ("Care Unit",          "text",     "Emergency"),
        ]
        self._pred_vars = {}
        for i, (lbl, ftype, default) in enumerate(fields):
            ttk.Label(form, text=lbl).grid(row=i//3, column=(i%3)*2,
                                            sticky="w", padx=6, pady=2)
            v = tk.StringVar(value=default)
            self._pred_vars[lbl] = v
            ttk.Entry(form, textvariable=v, width=18).grid(
                row=i//3, column=(i%3)*2+1, padx=6, pady=2)

        # ── Buttons row ───────────────────────────────────────────────────────
        btn_row_pred = ttk.Frame(p)
        btn_row_pred.pack(fill="x", padx=14, pady=6)
        ttk.Button(btn_row_pred, text="🔮  Predict",
                   command=self._run_prediction).pack(side="left", padx=(0, 8))
        ttk.Button(btn_row_pred, text="🗑  Clear Results",
                   style="Warn.TButton",
                   command=self._clear_prediction).pack(side="left")

        # ── Result cards ──────────────────────────────────────────────────────
        cards_row = ttk.Frame(p)
        cards_row.pack(fill="x", padx=14, pady=8)
        self._result_cards = {}

        for tgt, label in [
            ("daily_arrivals",            "Expected ED Arrivals"),
            ("mean_ed_wait_minutes",      "Expected ED Wait (min)"),
            ("icu_handover_delay_minutes","ICU Handover Delay Risk (min)"),
        ]:
            card = tk.Frame(cards_row, bg=CP["card"], bd=1, relief="solid",
                            highlightbackground=CP["border"])
            card.pack(side="left", fill="both", expand=True, padx=6, ipady=10, ipadx=10)
            title_lbl = tk.Label(card, text=label, bg=CP["card"],
                                  fg=CP["text2"], font=_font(9))
            title_lbl.pack(pady=(8,2))
            val_lbl = tk.Label(card, text="—", bg=CP["card"],
                                fg=CP["text"], font=_font(20,"bold"))
            val_lbl.pack()
            band_lbl = tk.Label(card, text="", bg=CP["card"],
                                 font=_font(9,"bold"))
            band_lbl.pack(pady=(2,8))
            self._result_cards[tgt] = (card, val_lbl, band_lbl)

        self._pred_log = ScrolledLog(p, height=4)
        self._pred_log.pack(fill="both", expand=True, padx=14, pady=4)

    def _get_float_input(self, label: str):
        txt = self._pred_vars[label].get().strip()
        if txt == "":
            return None
        try:
            return float(txt)
        except ValueError:
            return None

    def _build_live_sequence(self):
        if self.df_features is None or not hasattr(self, "_fe"):
            return None, "Feature state missing; using latest historical sequence."

        from pipeline import FEATURE_COLS

        feat_cols = [c for c in FEATURE_COLS if c in self.df_features.columns]
        if not feat_cols:
            return None, "No feature columns detected; using latest historical sequence."

        lookback = int(self.X_seq.shape[1])
        seq_df = self.df_features[feat_cols].fillna(0).tail(lookback).copy()
        if len(seq_df) < lookback:
            return None, "Insufficient lookback rows; using latest historical sequence."

        overrides = {}

        dt_txt = self._pred_vars["Date/Time"].get().strip()
        dt = pd.to_datetime(dt_txt, errors="coerce")
        if pd.notna(dt):
            dtt = dt.to_pydatetime()
            dow = dtt.weekday()
            mon = dtt.month
            overrides.update({
                "day_of_week":     float(dow),
                "month":           float(mon),
                "is_weekend":      float(dow >= 5),
                "season":          float(mon % 12 // 3),
                "day_of_week_sin": float(np.sin(2 * np.pi * dow / 7)),
                "day_of_week_cos": float(np.cos(2 * np.pi * dow / 7)),
                "month_sin":       float(np.sin(2 * np.pi * mon / 12)),
                "month_cos":       float(np.cos(2 * np.pi * mon / 12)),
            })
            if hasattr(self._fe, "UK_BANK_HOLIDAYS_2020_2026"):
                date_str = dtt.strftime("%Y-%m-%d")
                overrides["is_bank_holiday"] = float(
                    date_str in self._fe.UK_BANK_HOLIDAYS_2020_2026
                )

        day_of_week_manual = self._get_float_input("Day of Week")
        if day_of_week_manual is not None:
            d = day_of_week_manual % 7
            overrides.update({
                "day_of_week":     d,
                "is_weekend":      float(d >= 5),
                "day_of_week_sin": float(np.sin(2 * np.pi * d / 7)),
                "day_of_week_cos": float(np.cos(2 * np.pi * d / 7)),
            })

        temp    = self._get_float_input("Temperature (°C)")
        precip  = self._get_float_input("Precipitation (mm)")
        traffic = self._get_float_input("Traffic Index")
        age     = self._get_float_input("Age")

        if temp    is not None: overrides["temperature"]        = temp
        if precip  is not None: overrides["precipitation"]      = precip
        if traffic is not None: overrides["traffic_flow_index"] = traffic
        if age     is not None: overrides["mean_age"]           = age

        gender_txt = self._pred_vars["Gender"].get().strip().upper()
        if gender_txt in ("M", "MALE"):
            overrides["pct_male"] = 1.0
        elif gender_txt in ("F", "FEMALE"):
            overrides["pct_male"] = 0.0

        roll_arr  = self._get_float_input("Rolling 7d Arrivals")
        roll_wait = self._get_float_input("Rolling 7d Wait")

        if roll_arr is not None:
            for col in seq_df.columns:
                if col.startswith("daily_arrivals_") and (
                    "lag" in col or "roll" in col
                ):
                    seq_df[col] = roll_arr
            overrides["daily_arrivals_roll7mean"] = roll_arr
            if "transfer_flow_rate" in seq_df.columns:
                seq_df["transfer_flow_rate"] = roll_arr / 24.0

        if roll_wait is not None:
            for col in seq_df.columns:
                if col.startswith("mean_ed_wait_minutes_") and (
                    "lag" in col or "roll" in col
                ):
                    seq_df[col] = roll_wait
            overrides["mean_ed_wait_minutes_roll7mean"] = roll_wait

        for col, val in overrides.items():
            if col in seq_df.columns:
                seq_df[col] = val

        applied = [c for c in overrides if c in seq_df.columns]
        ignored  = [c for c in overrides if c not in seq_df.columns]
        self._pred_log.append(
            f"ℹ Applied {len(applied)} override(s): {applied}"
        )
        if ignored:
            self._pred_log.append(
                f"⚠ {len(ignored)} override(s) not in feature set (ignored): {ignored}"
            )

        seq_raw    = seq_df.values.astype(np.float32)
        seq_scaled = self._fe.scaler.transform(seq_raw)
        return np.expand_dims(seq_scaled, axis=0), None

    def _clear_prediction(self):
        for tgt, (card, val_lbl, band_lbl) in self._result_cards.items():
            val_lbl.configure(text="—", fg=CP["text"])
            band_lbl.configure(text="", fg=CP["text"])
            card.configure(highlightbackground=CP["border"])
        self._pred_log.clear()
        self._pred_log.append("🗑 Results cleared — enter new values and press Predict.")
        self.status.set("Results cleared — ready for new prediction")

    def _run_prediction(self):
        if self.cnn_model is None:
            messagebox.showwarning("No model", "Train a CNN-LSTM model first."); return
        if self.X_seq is None or len(self.X_seq) == 0:
            messagebox.showwarning("No sequences", "Run Feature Engineering first."); return

        for tgt, (card, val_lbl, band_lbl) in self._result_cards.items():
            val_lbl.configure(text="…", fg=CP["muted"])
            band_lbl.configure(text="", fg=CP["text"])
            card.configure(highlightbackground=CP["border"])
        self.update_idletasks()

        try:
            x_input, warn_msg = self._build_live_sequence()
            if x_input is None:
                x_input = self.X_seq[-1:].copy()
                if warn_msg:
                    self._pred_log.append(f"⚠ {warn_msg}")

            preds = self.cnn_model.predict(x_input)[0]

            from pipeline import TARGET_COLS
            tgts = TARGET_COLS[:len(preds)]

            bands = {
                "daily_arrivals":             [30,  37],
                "mean_ed_wait_minutes":       [456, 554],
                "icu_handover_delay_minutes": [588, 809],
            }
            band_colors = {
                "GREEN": CP["success"],
                "AMBER": CP["warn"],
                "RED":   CP["danger"],
            }

            for i, tgt in enumerate(tgts):
                val  = float(preds[i])
                lo, hi = bands.get(tgt, [0, 0])
                band = "GREEN" if val <= lo else ("AMBER" if val <= hi else "RED")
                card, val_lbl, band_lbl = self._result_cards[tgt]
                val_lbl.configure(text=f"{val:.1f}", fg=CP["text"])
                band_lbl.configure(text=band, fg=band_colors[band], bg=CP["card"])
                card.configure(highlightbackground=band_colors[band])

            result_str = {t: round(float(v), 3) for t, v in zip(tgts, preds)}
            self._pred_log.append(f"✅ Prediction: {result_str}")
            self.status.set("Prediction complete ✅")

        except Exception:
            err = traceback.format_exc()
            self._pred_log.append(f"ERROR:\n{err}")
            self.status.set("Prediction failed", "error")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = NHSForecasterApp()
    app.mainloop()
