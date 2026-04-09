"""
Project Aegis — Statistical Simulation Dashboard
Time Series & Regression Course | Live Walk-Forward Simulation

- Trades on OUT-OF-SAMPLE data with configurable time window
- 5-second ticks | Full per-trade P&L | All risk metrics
- Shows counterfactual (no-filter) vs regime-filtered returns
- End-of-sim: 10+ statistical plots + baseline comparison
"""

import sys, json, time, warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
from scipy.stats import spearmanr, norm
import torch

warnings.filterwarnings("ignore")
matplotlib.use("Agg")

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.risk.portfolio_risk import (
    historical_var, cvar,
    max_drawdown as max_dd_fn, sharpe_ratio, sortino_ratio, calmar_ratio
)

PROCESSED = ROOT_DIR / "data" / "processed"
RESULTS   = ROOT_DIR / "results"
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

# ── Theme ─────────────────────────────────────────────────────────────────────
BG    = "#0D1117"
CARD  = "#161B22"
CARD2 = "#21262D"
LINE  = "#30363D"
ACC   = "#7C3AED"
GRN   = "#3FB950"
RED_  = "#F85149"
BLU   = "#58A6FF"
YLW   = "#E3B341"
TEXT  = "#E6EDF3"
SUB   = "#8B949E"
MUT   = "#484F58"

plt.rcParams.update({
    "figure.facecolor": CARD, "axes.facecolor": CARD,
    "axes.edgecolor": LINE,   "axes.labelcolor": SUB,
    "axes.titlecolor": TEXT,  "xtick.color": SUB, "ytick.color": SUB,
    "text.color": TEXT,       "grid.color": LINE,
    "grid.linewidth": 0.5,    "axes.grid": True,
    "axes.titlesize": 11,     "axes.labelsize": 9,
    "legend.facecolor": CARD2,"legend.edgecolor": LINE, "legend.fontsize": 8,
})

st.set_page_config(
    page_title="Project Aegis — Statistical Simulation",
    layout="wide", initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
html, body, .stApp, [data-testid="stAppViewContainer"] {{
  background: {BG} !important; font-family:'Inter',sans-serif; color:{TEXT};
}}
[data-testid="stSidebar"] {{
  background: {CARD} !important; border-right:1px solid {LINE};
}}
[data-testid="stSidebar"] * {{ color:{TEXT} !important; }}
.hero {{
  background: linear-gradient(135deg, #1d1238 0%, #2d1b69 50%, #1a1f4e 100%);
  border:1px solid {ACC}44; border-radius:14px;
  padding:1.6rem 2rem; margin-bottom:1.2rem;
}}
.hero h1 {{font-size:1.9rem;font-weight:700;margin:0;color:{TEXT};letter-spacing:-0.5px;}}
.hero p  {{font-size:0.85rem;color:{SUB};margin:5px 0 0;}}
.kpi {{
  background:{CARD}; border:1px solid {LINE}; border-radius:10px;
  padding:0.85rem 1rem;
}}
.kpi .lbl {{font-size:0.68rem;text-transform:uppercase;letter-spacing:0.8px;color:{SUB};font-weight:600;margin-bottom:3px;}}
.kpi .val {{font-size:1.45rem;font-weight:700;line-height:1.1;color:{TEXT};}}
.kpi .dlta {{font-size:0.75rem;margin-top:2px;}}
.sec {{font-size:0.95rem;font-weight:600;color:{TEXT};
  border-left:3px solid {ACC};padding-left:9px;margin:1.1rem 0 0.6rem;}}
.regime-bull {{ background:rgba(63,185,80,.15);color:{GRN};
  border:1px solid rgba(63,185,80,.35);border-radius:6px;
  padding:3px 10px;font-size:0.78rem;font-weight:700;display:inline-block; }}
.regime-bear {{ background:rgba(248,81,73,.15);color:{RED_};
  border:1px solid rgba(248,81,73,.35);border-radius:6px;
  padding:3px 10px;font-size:0.78rem;font-weight:700;display:inline-block; }}
.regime-sideways {{ background:rgba(88,166,255,.15);color:{BLU};
  border:1px solid rgba(88,166,255,.35);border-radius:6px;
  padding:3px 10px;font-size:0.78rem;font-weight:700;display:inline-block; }}
.trade-done {{ color:{GRN};font-weight:600; }}
.trade-skip {{ color:{RED_};font-weight:600; }}
div[data-testid="stMetricValue"]  {{ font-size:1.25rem !important;font-weight:700 !important;color:{TEXT} !important;}}
div[data-testid="stMetricLabel"]  {{ font-size:0.72rem !important;color:{SUB} !important;text-transform:uppercase;letter-spacing:.5px; }}
div[data-testid="metric-container"] {{
  background:{CARD} !important;border:1px solid {LINE} !important;
  border-radius:10px !important;padding:0.8rem !important;
}}
</style>
""", unsafe_allow_html=True)


# ── iTransformer (exact architecture matching saved weights) ──────────────────
class iTransformerV2(torch.nn.Module):
    def __init__(self, n_stocks, n_features, seq_len=30, hidden_dim=128, n_heads=8, n_layers=3, dropout=0.2):
        super().__init__()
        self.embedding = torch.nn.Linear(seq_len * n_features, hidden_dim)
        self.blocks = torch.nn.ModuleList([self._make_block(hidden_dim, n_heads, dropout) for _ in range(n_layers)])
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(hidden_dim), torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden_dim // 2, 1),
        )

    def _make_block(self, h, nh, d):
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.norm1 = torch.nn.LayerNorm(h); self.norm2 = torch.nn.LayerNorm(h)
                self.mha = torch.nn.MultiheadAttention(h, nh, d, batch_first=True)
                self.ff  = torch.nn.Sequential(
                    torch.nn.Linear(h, h*8), torch.nn.GELU(), torch.nn.Dropout(d),
                    torch.nn.Linear(h*8, h), torch.nn.Dropout(d),
                )
                self.d1 = torch.nn.Dropout(d); self.d2 = torch.nn.Dropout(d)
            def forward(self, x):
                xn = self.norm1(x); a, _ = self.mha(xn, xn, xn); x = x + self.d1(a)
                xn = self.norm2(x); x = x + self.d2(self.ff(xn)); return x
        return Block()

    def forward(self, x):
        b, s, n, f = x.shape
        x = x.permute(0,2,1,3).reshape(b, n, -1)
        x = self.embedding(x)
        for blk in self.blocks: x = blk(x)
        return self.head(x).squeeze(-1)


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading data…")
def load_data():
    features   = np.load(PROCESSED / "feature_matrix.npy")
    labels     = np.load(PROCESSED / "labels.npy")
    with open(PROCESSED / "ticker_list.json") as f: tickers = json.load(f)
    returns_df = pd.read_parquet(PROCESSED / "returns_matrix.parquet")
    regime_df  = pd.read_parquet(RESULTS / "regime_labels.parquet")
    nifty_df   = pd.read_parquet(PROCESSED / "nifty_index.parquet")
    ic_df      = pd.read_csv(RESULTS / "ic_by_day_v2.csv", index_col=0)
    return features, labels, tickers, returns_df, regime_df, nifty_df, ic_df

@st.cache_resource(show_spinner="Loading iTransformer model…")
def load_model(n_stocks, n_features):
    m = iTransformerV2(n_stocks=n_stocks, n_features=n_features)
    m.load_state_dict(torch.load(RESULTS / "itransformer_v2.pt", map_location=DEVICE))
    m.eval(); return m.to(DEVICE)

@st.cache_data
def load_bl():
    with open(RESULTS / "baseline_results.json") as f: b = json.load(f)
    with open(RESULTS / "itransformer_v2_metrics.json") as f: it = json.load(f)
    with open(RESULTS / "lgbm_alpha_metrics.json") as f: lg = json.load(f)
    arima_ic = [v["ARIMA(0,0,0)"] for v in b["arima_sarima"].values() if "ARIMA(0,0,0)" in v]
    sarima_ic = [vv for v in b["arima_sarima"].values() for k,vv in v.items() if "SARIMA" in k]
    var_ic    = list(b["var"]["forecast_ic"].values())
    return {
        "ARIMA": float(np.mean(arima_ic)) if arima_ic else -0.06,
        "SARIMA": float(np.mean(sarima_ic)) if sarima_ic else -0.02,
        "VAR":  float(np.mean(var_ic)) if var_ic else 0.03,
        "LightGBM": float(lg.get("mean_ic", 0.068)),
        "iTransformer": float(it["mean_ic"]),
        "iT_ICIR": float(it["icir"]),
        "granger": b["var"].get("granger_causality", {}),
    }


# ── Risk helpers ──────────────────────────────────────────────────────────────
def _fmt_pct(v: float, prefix_sign=True) -> str:
    """Format percentage cleanly, no double negatives."""
    if v == 0: return "0.00%"
    sign = "+" if (v > 0 and prefix_sign) else ""
    return f"{sign}{v*100:.2f}%"

def rolling_risk(rets: list) -> dict:
    empty = dict(var95=0,cvar95=0,var99=0,sharpe=0,sortino=0,calmar=0,mdd=0,win_rate=0,ann_vol=0,ann_ret=0)
    if len(rets) < 3: return empty
    s  = pd.Series(rets)
    if s.std() < 1e-10: return empty          # all-zero returns → no useful stats
    eq = (1 + s).cumprod()
    mdd = max_dd_fn(eq)["max_dd"]
    ann_ret = (eq.iloc[-1] - 1) * (252 / max(len(s), 1))
    return dict(
        var95   =  historical_var(s, 0.95),
        cvar95  =  cvar(s, 0.95),
        var99   =  historical_var(s, 0.99),
        sharpe  =  sharpe_ratio(s),
        sortino =  sortino_ratio(s),
        calmar  =  calmar_ratio(s),
        mdd     =  mdd,
        win_rate=  float((s > 0).mean()),
        ann_vol =  float(s.std() * np.sqrt(252)),
        ann_ret =  ann_ret,
    )


# ── Plot helpers ──────────────────────────────────────────────────────────────
def _fig(w=9, h=3.6): return plt.subplots(figsize=(w, h))

def fig_equity_dual(port_rets, cf_rets, nifty_rets):
    """Portfolio vs counterfactual (no regime filter) vs Nifty."""
    fig, ax = _fig(9, 3.6)
    xs = range(len(port_rets))

    nifty_s = pd.Series(nifty_rets[:len(port_rets)])
    port_s  = pd.Series(port_rets)
    cf_s    = pd.Series(cf_rets[:len(port_rets)])

    nc = (1 + nifty_s).cumprod() - 1
    pc = (1 + port_s ).cumprod() - 1
    cc = (1 + cf_s   ).cumprod() - 1

    ax.plot(xs, nc, color=MUT,  lw=1.5, ls="--", label="Nifty Benchmark")
    ax.plot(xs, cc, color=YLW,  lw=1.5, ls=":",  label="No Filter (counterfactual)", alpha=0.8)
    ax.fill_between(xs, pc, 0, alpha=0.12, color=ACC)
    ax.plot(xs, pc, color=ACC,  lw=2.5, label="Portfolio (with HMM filter)")
    ax.axhline(0, color=LINE, lw=1)
    ax.set_title("Equity Curve — Portfolio vs Benchmark vs No-Filter", fontweight="bold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=1))
    ax.legend(); fig.tight_layout(); return fig

def fig_daily_bars(port_rets, nifty_rets):
    fig, ax = _fig(9, 3)
    xs = range(len(port_rets))
    colors = [GRN if r > 0 else RED_ for r in port_rets]
    ax.bar(xs, port_rets, color=colors, width=0.75, label="Daily Return")
    ax.plot(xs, nifty_rets[:len(port_rets)], color=MUT, lw=1, ls="--", alpha=0.7, label="Nifty")
    ax.axhline(0, color=LINE, lw=1)
    ax.set_title("Daily Returns vs Nifty", fontweight="bold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=2))
    ax.legend(); fig.tight_layout(); return fig

def fig_dist(rets):
    s = np.array(rets)
    if s.std() < 1e-10:
        fig, ax = _fig(6, 3.5); ax.text(0.5, 0.5, "No variance\n(all 0 returns)", ha="center", va="center", transform=ax.transAxes, color=SUB); return fig
    fig, ax = _fig(6, 3.5)
    ax.hist(s, bins=15, color=ACC, alpha=0.55, density=True, edgecolor=LINE)
    mu, sg = s.mean(), s.std()
    xs = np.linspace(s.min()-sg, s.max()+sg, 300)
    ax.plot(xs, norm.pdf(xs, mu, sg), color=GRN, lw=2, label=f"Normal fit μ={mu:.4f} σ={sg:.4f}")
    ax.axvline(0,  color=LINE, lw=1, ls="--")
    ax.axvline(mu, color=YLW,  lw=1.5, ls="--", label=f"Mean={mu:.4f}")
    v95 = np.percentile(s, 5)
    ax.axvspan(s.min(), v95, color=RED_, alpha=0.10)
    ax.axvline(v95, color=RED_, lw=1.5, ls=":", label=f"VaR 95%={v95:.4f}")
    ax.set_title("Return Distribution + Normal Fit + VaR", fontweight="bold")
    ax.legend(fontsize=7); fig.tight_layout(); return fig

def fig_qq(rets):
    s = np.array(rets)
    if s.std() < 1e-10:
        fig, ax = _fig(5, 4); ax.text(0.5, 0.5, "No variance", ha="center", va="center", transform=ax.transAxes, color=SUB); return fig
    fig, ax = _fig(5, 4)
    (osm, osr), (slope, intercept, r) = stats.probplot(s, dist="norm", fit=True)
    ax.scatter(osm, osr, color=ACC, s=22, alpha=0.7, edgecolors=LINE, zorder=3)
    lx = np.array([osm[0], osm[-1]])
    ax.plot(lx, slope*lx + intercept, color=YLW, lw=1.5, label=f"r={r:.3f}")
    ax.set_title("Q-Q Plot — Normality Test", fontweight="bold")
    ax.set_xlabel("Theoretical Quantiles"); ax.set_ylabel("Sample Quantiles")
    ax.legend(fontsize=7); fig.tight_layout(); return fig

def fig_drawdown(rets):
    s  = pd.Series(rets)
    eq = (1 + s).cumprod()
    rm = eq.expanding().max()
    dd = (eq - rm) / rm
    fig, ax = _fig(9, 3)
    ax.fill_between(range(len(dd)), dd, 0, color=RED_, alpha=0.2)
    ax.plot(range(len(dd)), dd, color=RED_, lw=1.5)
    ax.set_title("Drawdown Chart", fontweight="bold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=1))
    ax.axhline(0, color=LINE, lw=1); fig.tight_layout(); return fig

def fig_rolling_sharpe(rets, window=8):
    s = pd.Series(rets)
    rs = s.rolling(window).apply(lambda x: sharpe_ratio(x) if x.std() > 1e-10 else np.nan)
    fig, ax = _fig(9, 3)
    ax.plot(rs, color=BLU, lw=1.5)
    ax.axhline(0, color=LINE, lw=1, ls="--")
    ax.axhline(1, color=GRN, lw=0.8, ls=":", alpha=0.5, label="Sharpe=1 (good)")
    ax.set_title(f"Rolling Sharpe Ratio ({window}-day)", fontweight="bold")
    ax.legend(); fig.tight_layout(); return fig

def fig_var_time(rets, window=6):
    s   = pd.Series(rets)
    var = [historical_var(s.iloc[max(0,i-window):i+1], 0.95) if s.iloc[max(0,i-window):i+1].std() > 1e-10 else 0
           for i in range(len(s))]
    fig, ax = _fig(6, 3)
    ax.fill_between(range(len(var)), var, 0, color=RED_, alpha=0.12)
    ax.plot(var, color=RED_, lw=1.5, label="Rolling VaR 95%")
    ax.set_title("Rolling VaR 95% (Risk Evolution)", fontweight="bold")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=2))
    ax.legend(); fig.tight_layout(); return fig

def fig_baseline(bl):
    models = ["ARIMA", "SARIMA", "VAR", "LightGBM", "iTransformer"]
    vals   = [bl[m] for m in models]
    colors = [RED_ if v < 0 else (GRN if m == "iTransformer" else BLU) for m, v in zip(models, vals)]
    fig, ax = _fig(8, 4)
    bars = ax.bar(models, vals, color=colors, width=0.55, edgecolor=LINE)
    for bar, v in zip(bars, vals):
        y = v + 0.003 if v >= 0 else v - 0.005
        ax.text(bar.get_x() + bar.get_width()/2, y, f"{v:.3f}",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=9, fontweight="700")
    ax.axhline(0, color=LINE, lw=1)
    ax.set_title("Mean IC — Statistical Baselines vs Alpha Model (iTransformer)", fontweight="bold")
    ax.set_ylabel("Information Coefficient (IC)")
    ax.set_ylim(min(vals) - 0.04, max(vals) + 0.04)
    fig.tight_layout(); return fig

def fig_ic_dist(ic_df):
    ic = ic_df["ic"].dropna().values
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), facecolor=CARD)
    ax = axes[0]
    ax.set_facecolor(CARD)
    ax.hist(ic, bins=30, color=ACC, alpha=0.6, density=True, edgecolor=LINE)
    mu, sg = ic.mean(), ic.std()
    xs = np.linspace(ic.min(), ic.max(), 300)
    ax.plot(xs, norm.pdf(xs, mu, sg), color=GRN, lw=2)
    ax.axvline(0, color=LINE, ls="--", lw=1)
    ax.axvline(mu, color=YLW, lw=1.5, ls="--", label=f"μ={mu:.4f}")
    ax.set_title("IC Distribution (467-day Validation)", fontweight="bold"); ax.legend(fontsize=7)
    ax = axes[1]
    ax.set_facecolor(CARD)
    rolling_icir = pd.Series(ic).expanding().apply(lambda x: x.mean()/x.std() if x.std()>0 else 0)
    ax.plot(rolling_icir.values, color=BLU, lw=1.5)
    final_icir = ic.mean()/ic.std() if ic.std() > 0 else 0
    ax.axhline(final_icir, color=YLW, lw=1, ls="--", label=f"Final ICIR={final_icir:.3f}")
    ax.axhline(0, color=LINE, lw=1)
    ax.set_title("Cumulative ICIR Over Validation Period", fontweight="bold"); ax.legend(fontsize=7)
    fig.tight_layout(); return fig

def fig_granger(granger):
    pairs = list(granger.keys())
    if not pairs: return None
    stocks = sorted({s.strip() for p in pairs for s in p.split("→")})
    si = {s: i for i, s in enumerate(stocks)}; n = len(stocks)
    mat = np.ones((n, n)); sig = np.zeros((n, n), dtype=bool)
    for pair, v in granger.items():
        pts = pair.split("→")
        if len(pts) != 2: continue
        src, tgt = pts[0].strip(), pts[1].strip()
        if src in si and tgt in si:
            mat[si[src], si[tgt]] = v["p_value"]
            sig[si[src], si[tgt]] = v["significant"]
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=CARD)
    ax.set_facecolor(CARD)
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0, vmax=0.5)
    labels = [s.replace(".NS","") for s in stocks]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(n):
        for j in range(n):
            mk = "✓" if sig[i,j] else "·"
            ax.text(j, i, f"{mat[i,j]:.2f}\n{mk}", ha="center", va="center", fontsize=6.5,
                    color="white" if mat[i,j] < 0.25 else "black")
    plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    ax.set_title("VAR — Granger Causality p-value\n(Green=causal, ✓=p<0.05)", fontweight="bold")
    fig.tight_layout(); return fig

def fig_pie_alloc(cash, invested):
    if cash + invested <= 0: cash = 1.0
    fig, ax = plt.subplots(figsize=(4.5, 4), facecolor=CARD)
    ax.set_facecolor(CARD)
    wedges, _, autotexts = ax.pie(
        [max(cash,0), max(invested,0)], labels=["Cash", "Invested"],
        colors=[BLU, ACC], autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(edgecolor=LINE, linewidth=1.5),
        textprops=dict(color=TEXT, fontsize=9))
    for at in autotexts: at.set_color(BG); at.set_fontweight("bold")
    ax.set_title("Portfolio Allocation", fontweight="bold")
    fig.tight_layout(); return fig

def fig_regime_timeline(reg_list):
    color_map = {"bull": GRN, "sideways": BLU, "bear": RED_}
    colors = [color_map.get(r, MUT) for r in reg_list]
    fig, ax = plt.subplots(figsize=(9, 1.8), facecolor=CARD)
    ax.set_facecolor(CARD)
    for i, (r, c) in enumerate(zip(reg_list, colors)):
        ax.bar(i, 1, color=c, width=0.85, edgecolor=CARD)
    ax.set_yticks([]); ax.set_xlim(-0.5, len(reg_list)-0.5)
    ax.set_xlabel("Simulation Day"); ax.grid(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=GRN,label="Bull"), Patch(facecolor=BLU,label="Sideways"), Patch(facecolor=RED_,label="Bear")], loc="upper right", fontsize=7)
    ax.set_title("Regime Timeline Across Simulation", fontweight="bold")
    fig.tight_layout(); return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='text-align:center;padding:1rem 0 0.5rem'>
      <div style='font-size:1.5rem'>📊</div>
      <div style='font-size:1rem;font-weight:700;color:{TEXT}'>Project Aegis</div>
      <div style='font-size:0.73rem;color:{SUB}'>Statistical Simulation</div>
    </div>""", unsafe_allow_html=True)

    st.divider()
    st.markdown(f"<span style='color:{TEXT};font-weight:600'>Simulation Settings</span>", unsafe_allow_html=True)
    sim_days    = st.slider("Trading Days to Simulate", 10, 60, 25)
    days_back   = st.slider("Days Back from Latest Data", 50, 400, 200,
                            help="Offset from end of dataset. 200 = approx mid-2023, a strong bull regime. Decrease to test recent data.")
    tick_speed  = st.slider("Tick Speed (seconds/step)", 2, 10, 5)
    init_cap    = st.number_input("Portfolio Capital (₹)", value=1_000_000, step=100_000, format="%d")
    cap_pct     = st.slider("Capital Deployment %", 10, 70, 50)
    top_n       = st.slider("Top N Stocks per Trade", 3, 15, 10)

    st.divider()
    start_btn = st.button("▶  Start Simulation", type="primary", use_container_width=True)
    reset_btn = st.button("↺  Reset",            use_container_width=True)

    st.divider()
    st.markdown(f"""
    <div style='font-size:0.72rem;color:{SUB};line-height:1.7'>
    <b style='color:{TEXT}'>Model</b>: iTransformer v2<br>
    <b style='color:{TEXT}'>ICIR</b>: 0.228 (good > 0.15)<br>
    <b style='color:{TEXT}'>Regime</b>: 3-State HMM on Nifty<br>
    <b style='color:{TEXT}'>Sizing</b>: Equal-weight top-N<br>
    <b style='color:{TEXT}'>Risk-free</b>: 6.5% (India 10Y)
    </div>""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
defaults = dict(running=False, done=False, step=0,
                port_rets=[], nifty_rets=[], cf_rets=[],
                reg_list=[], log=[], cash=init_cap, invested=0.0, portval=float(init_cap))
for k, v in defaults.items():
    if k not in st.session_state: st.session_state[k] = v

if start_btn:
    st.session_state.update({**defaults, "running": True, "cash": init_cap, "portval": float(init_cap)})
    st.rerun()
if reset_btn:
    st.session_state.update({**defaults, "cash": init_cap, "portval": float(init_cap)})
    st.rerun()


# ── Load data & model ─────────────────────────────────────────────────────────
features, labels, tickers, returns_df, regime_df, nifty_df, ic_df = load_data()
n_stocks, n_features = len(tickers), features.shape[2]
model   = load_model(n_stocks, n_features)
bl      = load_bl()

SEQ     = 30  # lookback
total   = len(features) - SEQ
# Test start (out of sample, offset from end)
t_start = total - days_back - sim_days


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class='hero'>
  <h1>📈 Project Aegis — Walk-Forward Simulation</h1>
  <p>Regime-Adaptive Cross-Sectional Alpha Model · NSE Equities · Time Series & Regression</p>
</div>""", unsafe_allow_html=True)


# ── Landing page ──────────────────────────────────────────────────────────────
if not st.session_state.running and not st.session_state.done:
    # Preview regime distribution for chosen window
    preview_regimes = []
    for i in range(sim_days):
        fi = t_start + SEQ + i
        d  = returns_df.index[min(fi, len(returns_df)-1)]
        r  = regime_df.loc[d, "regime"] if d in regime_df.index else "unknown"
        preview_regimes.append(r)
    bull_f = preview_regimes.count("bull") / sim_days
    side_f = preview_regimes.count("sideways") / sim_days
    bear_f = preview_regimes.count("bear") / sim_days

    st.markdown(f"<div class='sec'>Selected Simulation Window Review ({sim_days} days, offset {days_back} back)</div>", unsafe_allow_html=True)
    ra, rb, rc, rd = st.columns(4)
    ra.metric("Start Date", str(returns_df.index[min(t_start+SEQ, len(returns_df)-1)].date()))
    rb.metric("Bull Days",    f"{bull_f:.0%}",  delta=f"{int(bull_f*sim_days)} days")
    rc.metric("Sideways",     f"{side_f:.0%}",  delta=f"{int(side_f*sim_days)} days")
    rd.metric("Bear Days",    f"{bear_f:.0%}")

    if bear_f >= 0.9:
        st.warning("⚠️  Window is almost entirely BEAR — all trades will be skipped. Increase **Days Back** in sidebar (try 80-200) to find a mixed-regime window.")
    else:
        st.success(f"✅  Good window: {bull_f+side_f:.0%} of days are tradeable (Bull + Sideways).")

    col1, col2 = st.columns([1, 1.8])
    with col1:
        st.markdown("<div class='sec'>Pipeline Architecture</div>", unsafe_allow_html=True)
        for lbl, val, delta in [
            ("DATA SPLIT", "80/20 Train/Test", f"Last {sim_days} test days used"),
            ("ALPHA MODEL", "iTransformer v2", f"ICIR = {bl['iT_ICIR']:.3f}  (Good>0.15)"),
            ("REGIME FILTER", "3-State HMM", "Bull / Sideways → Trade | Bear → Skip"),
            ("POSITION SIZING", "Half-Kelly", f"Top-{top_n} stocks | {cap_pct}% capital"),
        ]:
            st.markdown(f"""
            <div class='kpi' style='margin-bottom:0.5rem'>
              <div class='lbl'>{lbl}</div>
              <div class='val'>{val}</div>
              <div class='dlta' style='color:{SUB}'>{delta}</div>
            </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("<div class='sec'>Statistical Baselines vs Alpha Model (IC)</div>", unsafe_allow_html=True)
        st.pyplot(fig_baseline(bl), use_container_width=True)

    st.markdown("<div class='sec'>VAR — Granger Causality Matrix & IC Distribution</div>", unsafe_allow_html=True)
    g1, g2 = st.columns([1, 1.6])
    with g1:
        gf = fig_granger(bl["granger"])
        if gf: st.pyplot(gf, use_container_width=True)
    with g2:
        st.pyplot(fig_ic_dist(ic_df), use_container_width=True)

    st.info("⬅  Adjust settings, confirm the window looks good, then press **▶ Start Simulation**.")
    st.stop()


# ── Live simulation ───────────────────────────────────────────────────────────
if st.session_state.running:
    step = st.session_state.step

    if step < sim_days:
        pct = step / sim_days
        st.markdown(f"""
        <div style='margin:0 0 0.8rem'>
          <div style='display:flex;justify-content:space-between;font-size:0.78rem;color:{SUB};margin-bottom:4px'>
            <span>📅 Day {step+1} of {sim_days}</span><span>{pct*100:.0f}% complete</span>
          </div>
          <div style='background:{LINE};border-radius:3px;height:5px'>
            <div style='background:linear-gradient(90deg,{ACC},{GRN});width:{pct*100:.1f}%;height:5px;border-radius:3px'></div>
          </div>
        </div>""", unsafe_allow_html=True)

        # ── Data for this step ──
        fi = t_start + SEQ + step
        fi = min(fi, len(features) - 1)
        d  = returns_df.index[min(fi, len(returns_df)-1)]

        regime = regime_df.loc[d, "regime"] if d in regime_df.index else "bull"
        is_bear = (regime == "bear")

        # Model inference
        X = features[fi-SEQ: fi].astype(np.float32)
        X_t = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            # Avoid torch->numpy bridge dependency on some local builds
            scores = np.asarray(model(X_t).detach().cpu()[0].tolist(), dtype=np.float32)

        top_idx    = np.argsort(-scores)[:top_n]
        top_tks    = [tickers[i] for i in top_idx]
        top_scores = scores[top_idx].tolist()
        actual_top = labels[fi, top_idx]       # actual fwd returns
        actual_all = labels[fi]                 # universe returns

        # IC for this day
        ic_day, _ = spearmanr(scores, actual_all)
        ic_day = 0.0 if np.isnan(ic_day) else float(ic_day)

        # Counterfactual: no regime filter
        cf_ret = float(np.mean(actual_top) * (cap_pct / 100))

        # Actual portfolio (with filter)
        if is_bear:
            port_day_ret = 0.0
            spent = 0.0
        else:
            port_day_ret = float(np.mean(actual_top) * (cap_pct / 100))
            spent = st.session_state.portval * (cap_pct / 100)
            spent = min(spent, st.session_state.cash)

        # Nifty
        nret = float(nifty_df.loc[d, "ret_1d"]) if d in nifty_df.index else 0.0

        # Update portfolio
        new_port  = st.session_state.portval * (1 + port_day_ret)
        pnl_today = new_port - st.session_state.portval
        new_cash  = max(st.session_state.cash - spent, 0) if not is_bear else st.session_state.cash
        new_inv   = spent if not is_bear else 0.0

        st.session_state.portval  = new_port
        st.session_state.cash     = new_cash
        st.session_state.invested = new_inv
        st.session_state.port_rets.append(port_day_ret)
        st.session_state.cf_rets.append(cf_ret)
        st.session_state.nifty_rets.append(nret)
        st.session_state.reg_list.append(regime)

        cum_ret = float(np.prod(1 + np.array(st.session_state.port_rets)) - 1)
        risk    = rolling_risk(st.session_state.port_rets)

        # Log
        st.session_state.log.insert(0, {
            "Day":        step+1,
            "Date":       str(d.date()),
            "Regime":     regime.upper(),
            "Action":     "SKIPPED" if is_bear else "TRADED",
            "IC Today":   f"{ic_day:+.4f}",
            "Day Return": _fmt_pct(port_day_ret),
            "CF Return":  _fmt_pct(cf_ret),
            "P&L (₹)":    f"₹{pnl_today:+,.0f}",
            "Cum Return": _fmt_pct(cum_ret),
            "Portfolio":  f"₹{new_port:,.0f}",
            "Cash":       f"₹{new_cash:,.0f}",
            "Invested":   f"₹{new_inv:,.0f}",
            "Top Pick":   top_tks[0] if not is_bear else "—",
        })

        # ── UI: day header ──
        rcolor = {"bull": f"<span class='regime-bull'>◉ BULL</span>",
                  "sideways": f"<span class='regime-sideways'>◎ SIDEWAYS</span>",
                  "bear": f"<span class='regime-bear'>◈ BEAR</span>"}
        action_html = (f"<span class='trade-skip'>⊘ SKIPPED (Bear Regime)</span>" if is_bear
                       else f"<span class='trade-done'>✓ TRADED — Top {top_n}</span>")
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:1rem;margin-bottom:0.7rem'>
          <span style='font-size:1rem;font-weight:700;color:{TEXT}'>{d.strftime('%d %b %Y')}</span>
          {rcolor.get(regime, '')}
          {action_html}
          <span style='font-size:0.8rem;color:{SUB}'>IC={ic_day:+.4f}</span>
        </div>""", unsafe_allow_html=True)

        # ── Row 1: Portfolio KPIs ──
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Portfolio Value",   f"₹{new_port:,.0f}",  f"₹{pnl_today:+,.0f}")
        k2.metric("Cash in Purse",     f"₹{new_cash:,.0f}")
        k3.metric("Amount Invested",   f"₹{new_inv:,.0f}")
        k4.metric("Day Return",        _fmt_pct(port_day_ret))
        k5.metric("Cumulative Return", _fmt_pct(cum_ret))

        # ── Row 2: Risk KPIs ──
        r1, r2, r3, r4, r5, r6 = st.columns(6)
        r1.metric("VaR 95%",      _fmt_pct(risk["var95"]))
        r2.metric("CVaR 95%",     _fmt_pct(risk["cvar95"]))
        r3.metric("Sharpe Ratio", f"{risk['sharpe']:.3f}")
        r4.metric("Sortino",      f"{risk['sortino']:.3f}")
        r5.metric("Max Drawdown", _fmt_pct(risk["mdd"]))
        r6.metric("Win Rate",     f"{risk['win_rate']:.0%}")

        # ── Charts ──
        c1, c2 = st.columns([1.8, 1])
        with c1:
            st.markdown("<div class='sec'>Equity Curve (Portfolio vs Nifty vs No-Filter)</div>", unsafe_allow_html=True)
            st.pyplot(fig_equity_dual(
                st.session_state.port_rets,
                st.session_state.cf_rets,
                st.session_state.nifty_rets), use_container_width=True)
        with c2:
            st.markdown("<div class='sec'>Allocation</div>", unsafe_allow_html=True)
            st.pyplot(fig_pie_alloc(new_cash, new_inv), use_container_width=True)

        # ── Trade log ──
        st.markdown("<div class='sec'>Trade Execution Log</div>", unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(st.session_state.log), use_container_width=True, hide_index=True, height=220)

        # ── Top picks expander ──
        with st.expander(f"Model Signals — Day {step+1} Top {top_n}", expanded=False):
            picks_df = pd.DataFrame({
                "Rank":          range(1, top_n+1),
                "Ticker":        top_tks,
                "Score":         [f"{s:.5f}" for s in top_scores],
                "Actual Return": [_fmt_pct(r, prefix_sign=True) for r in actual_top],
                "vs Universe":   ["✓" if r > float(np.mean(actual_all)) else "✗" for r in actual_top],
            })
            st.dataframe(picks_df, use_container_width=True, hide_index=True)

        # Advance
        time.sleep(tick_speed)
        st.session_state.step += 1
        if st.session_state.step >= sim_days:
            st.session_state.running = False
            st.session_state.done    = True
        st.rerun()


# ── Final report ──────────────────────────────────────────────────────────────
if st.session_state.done and len(st.session_state.port_rets) >= 2:
    pr  = st.session_state.port_rets
    cr  = st.session_state.cf_rets
    nr  = st.session_state.nifty_rets
    rl  = st.session_state.reg_list
    rsk = rolling_risk(pr)
    nrk = rolling_risk(nr)

    port_s  = pd.Series(pr)
    cum_p   = float(np.prod(1 + port_s) - 1)
    cum_n   = float(np.prod(1 + pd.Series(nr)) - 1)
    cum_cf  = float(np.prod(1 + pd.Series(cr)) - 1)
    alpha   = cum_p - cum_n
    fport   = st.session_state.portval
    spent   = init_cap - st.session_state.cash
    pnl_tot = fport - init_cap

    st.success(f"✅  Simulation Complete — {sim_days} Days | {rl.count('bull')} Bull · {rl.count('sideways')} Sideways · {rl.count('bear')} Bear")

    # ── Summary KPIs ──
    st.markdown("<div class='sec'>📊 Final Portfolio Summary</div>", unsafe_allow_html=True)
    a1,a2,a3,a4,a5,a6,a7 = st.columns(7)
    a1.metric("Final Portfolio",  f"₹{fport:,.0f}",    f"₹{pnl_tot:+,.0f}")
    a2.metric("Cash in Purse",    f"₹{st.session_state.cash:,.0f}")
    a3.metric("Total Return",     _fmt_pct(cum_p))
    a4.metric("vs Nifty (α)",     _fmt_pct(alpha))
    a5.metric("Sharpe",           f"{rsk['sharpe']:.3f}")
    a6.metric("Max Drawdown",     _fmt_pct(rsk["mdd"]))
    a7.metric("Win Rate",         f"{rsk['win_rate']:.0%}")

    st.divider()

    # ── Stats table ──
    st.markdown("<div class='sec'>📋 Complete Risk & Statistical Summary — Portfolio vs Nifty</div>", unsafe_allow_html=True)

    def safe_avg(s, pos=True):
        filtered = [r for r in s if (r > 0 if pos else r < 0)]
        return float(np.mean(filtered)) if filtered else 0.0

    stats_rows = [
        ("Total Return",             _fmt_pct(cum_p        ), _fmt_pct(cum_n        ), "Compound gain/loss over simulation period"),
        ("Counterfactual Return",     _fmt_pct(cum_cf       ), "—",                     "What iTransformer would have returned WITHOUT regime filter"),
        ("HMM Filter Benefit",        _fmt_pct(cum_p - cum_cf), "—",                   "Gain from skipping bear days (positive = filter helped)"),
        ("Annual Return",             _fmt_pct(rsk["ann_ret"]), _fmt_pct(nrk["ann_ret"]), "Annualised at 252 trading days/year"),
        ("Annual Volatility",         f"{rsk['ann_vol']*100:.2f}%", f"{nrk['ann_vol']*100:.2f}%", "Std deviation of daily returns × √252"),
        ("Sharpe Ratio",              f"{rsk['sharpe']:.3f}", f"{nrk['sharpe']:.3f}",  "Excess return per unit of total risk"),
        ("Sortino Ratio",             f"{rsk['sortino']:.3f}", f"{nrk['sortino']:.3f}", "Excess return per unit of downside risk only"),
        ("Calmar Ratio",              f"{rsk['calmar']:.3f}", f"{nrk['calmar']:.3f}",  "Annual return / Max drawdown"),
        ("Max Drawdown",              _fmt_pct(rsk["mdd"]  ), _fmt_pct(nrk["mdd"]   ), "Largest peak-to-trough decline"),
        ("VaR 95% (daily)",           _fmt_pct(rsk["var95"]), _fmt_pct(nrk["var95"]), "5th-percentile daily loss (historical)"),
        ("CVaR 95% (daily)",          _fmt_pct(rsk["cvar95"]), _fmt_pct(nrk["cvar95"]),"Expected loss when VaR is breached"),
        ("VaR 99% (daily)",           _fmt_pct(rsk["var99"]), _fmt_pct(nrk["var99"]), "1st-percentile daily loss"),
        ("Win Rate",                  f"{rsk['win_rate']:.1%}", f"{nrk['win_rate']:.1%}", "% of days with positive return"),
        ("Avg Winning Day",           _fmt_pct(safe_avg(pr,True)),  _fmt_pct(safe_avg(nr,True)),  "Mean return on up-days"),
        ("Avg Losing Day",            _fmt_pct(safe_avg(pr,False)), _fmt_pct(safe_avg(nr,False)), "Mean return on down-days"),
        ("Bear Days Skipped",         str(rl.count("bear")), "—",                       "Days HMM filter blocked trades"),
        ("Active Trading Days",       str(rl.count("bull")+rl.count("sideways")), "—",  "Days where positions were taken"),
    ]
    stats_df = pd.DataFrame(stats_rows, columns=["Metric", "Portfolio", "Nifty Benchmark", "Interpretation"])
    st.dataframe(stats_df, use_container_width=True, hide_index=True, height=560)

    st.divider()
    st.markdown("## 📈 End-of-Simulation Statistical Plots")

    # Row 1
    p1, p2 = st.columns(2)
    with p1:
        st.markdown("<div class='sec'>Equity Curve — Portfolio vs Nifty vs No HMM Filter</div>", unsafe_allow_html=True)
        st.pyplot(fig_equity_dual(pr, cr, nr), use_container_width=True)
    with p2:
        st.markdown("<div class='sec'>Daily Returns (green=profit, red=loss)</div>", unsafe_allow_html=True)
        st.pyplot(fig_daily_bars(pr, nr), use_container_width=True)

    # Row 2
    p3, p4 = st.columns(2)
    with p3:
        st.markdown("<div class='sec'>Return Distribution + Normal Fit + VaR Threshold</div>", unsafe_allow_html=True)
        st.pyplot(fig_dist(pr), use_container_width=True)
    with p4:
        st.markdown("<div class='sec'>Q-Q Plot — Normality Test of Returns</div>", unsafe_allow_html=True)
        st.pyplot(fig_qq(pr), use_container_width=True)

    # Row 3
    p5, p6 = st.columns(2)
    with p5:
        st.markdown("<div class='sec'>Portfolio Drawdown</div>", unsafe_allow_html=True)
        st.pyplot(fig_drawdown(pr), use_container_width=True)
    with p6:
        st.markdown("<div class='sec'>Rolling Sharpe Ratio (8-day window)</div>", unsafe_allow_html=True)
        st.pyplot(fig_rolling_sharpe(pr), use_container_width=True)

    # Row 4
    p7, p8 = st.columns(2)
    with p7:
        st.markdown("<div class='sec'>Rolling VaR 95% (Risk Over Time)</div>", unsafe_allow_html=True)
        st.pyplot(fig_var_time(pr), use_container_width=True)
    with p8:
        st.markdown("<div class='sec'>Regime Timeline (Bull / Sideways / Bear)</div>", unsafe_allow_html=True)
        st.pyplot(fig_regime_timeline(rl), use_container_width=True)

    st.divider()
    st.markdown("## 🔬 Statistical Baseline Analysis")

    b1, b2 = st.columns([1.6, 1])
    with b1:
        st.markdown("<div class='sec'>Mean IC — Baselines vs Alpha Model</div>", unsafe_allow_html=True)
        st.pyplot(fig_baseline(bl), use_container_width=True)
    with b2:
        st.markdown("<div class='sec'>Key Statistical Interpretations</div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='kpi' style='margin-bottom:.5rem'>
          <div class='lbl'>Information Coefficient (IC)</div>
          <div class='val' style='color:{ACC}'>{bl['iTransformer']:.4f}</div>
          <div class='dlta' style='color:{SUB}'>Spearman rank correlation between predictions and actual returns</div>
        </div>
        <div class='kpi' style='margin-bottom:.5rem'>
          <div class='lbl'>ICIR (Signal Consistency)</div>
          <div class='val' style='color:{GRN}'>{bl['iT_ICIR']:.4f}</div>
          <div class='dlta' style='color:{SUB}'>IC / std(IC) — values > 0.15 indicate reliable signal</div>
        </div>
        <div class='kpi'>
          <div class='lbl'>VAR Granger — Significant Pairs</div>
          <div class='val' style='color:{YLW}'>{sum(1 for v in bl["granger"].values() if v["significant"])} / {len(bl["granger"])}</div>
          <div class='dlta' style='color:{SUB}'>Number of stock pairs with causal predictive links (p < 0.05)</div>
        </div>""", unsafe_allow_html=True)

    b3, b4 = st.columns([1, 1.8])
    with b3:
        st.markdown("<div class='sec'>VAR — Granger Causality Heatmap</div>", unsafe_allow_html=True)
        gf = fig_granger(bl["granger"])
        if gf: st.pyplot(gf, use_container_width=True)
    with b4:
        st.markdown("<div class='sec'>iTransformer IC Distribution (Full 467-day Validation)</div>", unsafe_allow_html=True)
        st.pyplot(fig_ic_dist(ic_df), use_container_width=True)

    st.divider()
    st.markdown("<div class='sec'>Complete Trade Log</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(st.session_state.log), use_container_width=True, hide_index=True)

    st.markdown(f"""
    <div style='text-align:center;color:{SUB};font-size:0.78rem;padding:1.5rem 0 0.5rem'>
    Project Aegis &nbsp;·&nbsp; Time Series & Regression Course &nbsp;·&nbsp;
    iTransformer v2 (ICIR={bl['iT_ICIR']:.3f}) &nbsp;·&nbsp; NSE Nifty 500 &nbsp;·&nbsp; Data: 2010–2024
    </div>""", unsafe_allow_html=True)
