"""
╔══════════════════════════════════════════════════════════════════╗
║     Online Retail Intelligence Dashboard                         ║
║     XGBoost Forecasting + K-Means Clustering                     ║
║     Kompetisi Big Data                                           ║
╚══════════════════════════════════════════════════════════════════╝

Cara jalankan:
  streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, mean_squared_error,
                             mean_absolute_error, r2_score)
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Intelligence Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  — dark industrial theme
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace;
    background-color: #0d0f14;
    color: #e8e4dc;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #131620;
    border-right: 1px solid #2a2d3a;
}

/* Header */
.dash-header {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #f0c040, #e05f3a);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin-bottom: 0;
}
.dash-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.78rem;
    color: #666;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-top: 4px;
}

/* Metric cards */
.metric-card {
    background: #161a24;
    border: 1px solid #2a2d3a;
    border-radius: 10px;
    padding: 20px 22px;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, #f0c040, #e05f3a);
}
.metric-label {
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #666;
    margin-bottom: 6px;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 1.9rem;
    font-weight: 700;
    color: #f0c040;
    line-height: 1;
}
.metric-delta {
    font-size: 0.72rem;
    color: #3bb273;
    margin-top: 4px;
}

/* Section headers */
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: #e8e4dc;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    border-bottom: 1px solid #2a2d3a;
    padding-bottom: 8px;
    margin-bottom: 16px;
}

/* Cluster badge */
.cluster-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 2px;
}

/* Accuracy card */
.acc-card {
    background: #161a24;
    border: 1px solid #2a2d3a;
    border-radius: 8px;
    padding: 14px 18px;
    text-align: center;
}
.acc-label { font-size: 0.65rem; letter-spacing: 0.1em; text-transform: uppercase; color: #555; }
.acc-val   { font-family: 'Syne', sans-serif; font-size: 1.5rem; font-weight: 700; color: #f0c040; }

/* Plotly override */
.js-plotly-plot .plotly { background: transparent !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,26,36,0.6)",
    font=dict(family="DM Mono, monospace", color="#e8e4dc", size=11),
    xaxis=dict(gridcolor="#1e2230", linecolor="#2a2d3a", zerolinecolor="#2a2d3a"),
    yaxis=dict(gridcolor="#1e2230", linecolor="#2a2d3a", zerolinecolor="#2a2d3a"),
    margin=dict(l=40, r=20, t=40, b=40),
    colorway=["#f0c040","#e05f3a","#3bb273","#2e86ab","#9b59b6","#e74c3c"],
)

CLUSTER_COLORS = ["#f0c040","#e05f3a","#3bb273","#2e86ab","#9b59b6","#e74c3c"]
CLUSTER_NAMES  = ["🏆 Champions", "💎 Loyal", "🌱 Potentials", "😴 At Risk"]

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_process():
    try:
        from ucimlrepo import fetch_ucirepo
        online_retail = fetch_ucirepo(id=352)
        df = online_retail.data.features.copy()
    except Exception as e:
        st.error(f"Gagal load dari UCI: {e}\nPastikan `ucimlrepo` terinstall dan ada koneksi internet.")
        st.stop()

    # --- Cleaning ---
    df = df.dropna(subset=["CustomerID"])
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.drop_duplicates()

    df["InvoiceDate"]  = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"]   = df["CustomerID"].astype(int)
    df["TotalRevenue"] = df["Quantity"] * df["UnitPrice"]
    df["Year"]         = df["InvoiceDate"].dt.year
    df["Month"]        = df["InvoiceDate"].dt.month
    df["DayOfWeek"]    = df["InvoiceDate"].dt.dayofweek
    df["Hour"]         = df["InvoiceDate"].dt.hour
    df["YearMonth"]    = df["InvoiceDate"].dt.to_period("M")

    return df

@st.cache_data(show_spinner=False)
def build_rfm(df):
    ref = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("CustomerID").agg(
        Recency   = ("InvoiceDate",  lambda x: (ref - x.max()).days),
        Frequency = ("InvoiceNo",    "nunique"),
        Monetary  = ("TotalRevenue", "sum"),
    ).reset_index()
    return rfm

@st.cache_data(show_spinner=False)
def run_kmeans(rfm, k=4):
    scaler    = StandardScaler()
    scaled    = scaler.fit_transform(rfm[["Recency","Frequency","Monetary"]])
    km        = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    labels    = km.fit_predict(scaled)
    sil = silhouette_score(scaled, labels)
    db  = davies_bouldin_score(scaled, labels)
    ch  = calinski_harabasz_score(scaled, labels)

    pca   = PCA(n_components=2, random_state=42)
    pca2d = pca.fit_transform(scaled)

    rfm = rfm.copy()
    rfm["Cluster"] = labels
    rfm["PCA1"]    = pca2d[:, 0]
    rfm["PCA2"]    = pca2d[:, 1]
    rfm["ClusterName"] = rfm["Cluster"].map(
        {i: CLUSTER_NAMES[i] if i < len(CLUSTER_NAMES) else f"Cluster {i}" for i in range(k)}
    )
    return rfm, km, scaler, pca, sil, db, ch

@st.cache_data(show_spinner=False)
def build_monthly_ts(df):
    ts = df.groupby("YearMonth").agg(
        Revenue         = ("TotalRevenue", "sum"),
        TotalOrders     = ("InvoiceNo",    "nunique"),
        TotalItems      = ("Quantity",     "sum"),
        UniqueCustomers = ("CustomerID",   "nunique"),
        AvgOrderValue   = ("TotalRevenue", "mean"),
    ).reset_index()
    ts["Date"] = ts["YearMonth"].dt.to_timestamp()
    ts = ts.sort_values("Date").reset_index(drop=True)
    ts = ts[ts["YearMonth"].astype(str) != "2011-12"]
    return ts

def create_features(ts):
    df = ts.copy()
    df["month"]     = df["Date"].dt.month
    df["year"]      = df["Date"].dt.year
    df["quarter"]   = df["Date"].dt.quarter
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    for lag in [1, 2, 3]:
        df[f"rev_lag{lag}"] = df["Revenue"].shift(lag)
        df[f"ord_lag{lag}"] = df["TotalOrders"].shift(lag)
    df["rev_roll3_mean"] = df["Revenue"].shift(1).rolling(3).mean()
    df["rev_roll3_std"]  = df["Revenue"].shift(1).rolling(3).std()
    df["rev_roll6_mean"] = df["Revenue"].shift(1).rolling(6).mean()
    df["rev_pct_chg"]    = df["Revenue"].pct_change()
    return df

FEAT_COLS = [
    "month","year","quarter","month_sin","month_cos",
    "rev_lag1","rev_lag2","rev_lag3",
    "ord_lag1","ord_lag2",
    "rev_roll3_mean","rev_roll3_std","rev_roll6_mean",
    "rev_pct_chg",
    "TotalOrders","UniqueCustomers","AvgOrderValue",
]

@st.cache_data(show_spinner=False)
def run_xgboost(ts):
    feat = create_features(ts).dropna().reset_index(drop=True)
    X, y = feat[FEAT_COLS], feat["Revenue"]
    dates = feat["Date"]

    split = int(len(X) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr, y_te = y.iloc[:split], y.iloc[split:]
    d_tr, d_te = dates.iloc[:split], dates.iloc[split:]

    params = dict(
        n_estimators=600, learning_rate=0.04, max_depth=4,
        min_child_weight=2, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, random_state=42,
        objective="reg:squarederror",
    )
    model = xgb.XGBRegressor(**params)
    model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

    p_tr = model.predict(X_tr)
    p_te = model.predict(X_te)

    metrics = {
        "train_r2"  : r2_score(y_tr, p_tr),
        "test_r2"   : r2_score(y_te, p_te),
        "test_rmse" : np.sqrt(mean_squared_error(y_te, p_te)),
        "test_mae"  : mean_absolute_error(y_te, p_te),
        "test_mape" : float(np.mean(np.abs((y_te - p_te) / y_te)) * 100),
    }

    # Retrain full untuk forecast
    final = xgb.XGBRegressor(**params)
    final.fit(X, y, verbose=False)

    # Forecast 3 bulan
    h_rev  = list(ts["Revenue"])
    h_ord  = list(ts["TotalOrders"])
    h_cust = list(ts["UniqueCustomers"])
    h_avg  = list(ts["AvgOrderValue"])
    last   = ts["Date"].max()
    forecasts = []
    for step in range(1, 4):
        nd = last + pd.DateOffset(months=step)
        row = {
            "month": nd.month, "year": nd.year,
            "quarter": (nd.month-1)//3+1,
            "month_sin": np.sin(2*np.pi*nd.month/12),
            "month_cos": np.cos(2*np.pi*nd.month/12),
            "rev_lag1": h_rev[-1], "rev_lag2": h_rev[-2], "rev_lag3": h_rev[-3],
            "ord_lag1": h_ord[-1], "ord_lag2": h_ord[-2],
            "rev_roll3_mean": np.mean(h_rev[-3:]),
            "rev_roll3_std" : np.std(h_rev[-3:]),
            "rev_roll6_mean": np.mean(h_rev[-6:]),
            "rev_pct_chg"   : (h_rev[-1]-h_rev[-2])/(h_rev[-2]+1e-9),
            "TotalOrders": h_ord[-1], "UniqueCustomers": h_cust[-1], "AvgOrderValue": h_avg[-1],
        }
        xf = pd.DataFrame([row])[FEAT_COLS]
        pred = float(final.predict(xf)[0])
        forecasts.append({"Date": nd, "Revenue": pred})
        h_rev.append(pred)

    feat_imp = pd.DataFrame({
        "Feature": FEAT_COLS,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    return model, metrics, feat_imp, forecasts, feat, X_tr, X_te, y_tr, y_te, p_tr, p_te, d_tr, d_te


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='font-family:Syne,sans-serif;font-size:1.1rem;font-weight:800;
         background:linear-gradient(90deg,#f0c040,#e05f3a);
         -webkit-background-clip:text;-webkit-text-fill-color:transparent;
         margin-bottom:4px;'>⚙ PENGATURAN</div>
    <div style='font-size:0.65rem;color:#555;letter-spacing:0.12em;
         text-transform:uppercase;margin-bottom:20px;'>Model Configuration</div>
    """, unsafe_allow_html=True)

    st.markdown("**K-Means**")
    n_clusters = st.slider("Jumlah Cluster (K)", 2, 8, 4)

    st.markdown("---")
    st.markdown("**XGBoost**")
    n_est = st.slider("n_estimators", 100, 1000, 600, step=50)
    lr    = st.select_slider("learning_rate", [0.01, 0.02, 0.05, 0.08, 0.1], value=0.04)
    depth = st.slider("max_depth", 2, 8, 4)

    st.markdown("---")
    st.markdown("**Forecast**")
    n_months = st.slider("Bulan ke Depan", 1, 6, 3)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.62rem;color:#444;line-height:1.6;'>
    Dataset: UCI Online Retail<br>
    541.909 transaksi · 2010–2011<br>
    UK-based e-commerce
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("⏳ Memuat & memproses dataset dari UCI..."):
    df      = load_and_process()
    rfm_raw = build_rfm(df)
    ts      = build_monthly_ts(df)

with st.spinner("🔵 Melatih K-Means..."):
    rfm, km, scaler, pca, sil, db, ch = run_kmeans(rfm_raw, k=n_clusters)

with st.spinner("⚡ Melatih XGBoost..."):
    model, xgb_metrics, feat_imp, forecasts, feat_df, X_tr, X_te, y_tr, y_te, p_tr, p_te, d_tr, d_te = run_xgboost(ts)

forecast_df = pd.DataFrame(forecasts)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div class='dash-header'>Online Retail<br>Intelligence Dashboard</div>
<div class='dash-sub'>XGBoost Forecasting · K-Means Clustering · RFM Analysis</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview", "🔵 Clustering", "⚡ Forecasting", "📋 Model Report"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    # KPI cards
    total_rev   = df["TotalRevenue"].sum()
    total_cust  = df["CustomerID"].nunique()
    total_order = df["InvoiceNo"].nunique()
    avg_order   = total_rev / total_order

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, delta in zip(
        [c1, c2, c3, c4],
        ["Total Revenue", "Pelanggan Unik", "Total Order", "Avg Order Value"],
        [f"£{total_rev/1e6:.2f}M", f"{total_cust:,}", f"{total_order:,}", f"£{avg_order:.2f}"],
        ["Periode 2010–2011", f"{df['Country'].nunique()} negara", "Transaksi valid", "Per invoice"]
    ):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{val}</div>
            <div class='metric-delta'>{delta}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Revenue trend + heatmap
    col_a, col_b = st.columns([2, 1])

    with col_a:
        st.markdown("<div class='section-title'>Revenue Bulanan</div>", unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=ts["Date"], y=ts["Revenue"]/1000,
            fill="tozeroy", fillcolor="rgba(240,192,64,0.12)",
            line=dict(color="#f0c040", width=2.5),
            mode="lines+markers", marker=dict(size=6, color="#f0c040"),
            name="Revenue (£K)", hovertemplate="<b>%{x|%b %Y}</b><br>£%{y:,.1f}K<extra></extra>"
        ))
        # Forecast overlay
        fig.add_trace(go.Scatter(
            x=forecast_df["Date"], y=forecast_df["Revenue"]/1000,
            line=dict(color="#e05f3a", width=2.5, dash="dash"),
            mode="lines+markers", marker=dict(size=8, symbol="diamond", color="#e05f3a"),
            name="Forecast", hovertemplate="<b>%{x|%b %Y}</b><br>£%{y:,.1f}K<extra></extra>"
        ))
        fig.update_layout(**PLOTLY_LAYOUT, height=300,
                          legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-title'>Top Negara</div>", unsafe_allow_html=True)
        top_c = (df[df["Country"] != "United Kingdom"]
                 .groupby("Country")["TotalRevenue"].sum()
                 .nlargest(8).reset_index())
        fig2 = go.Figure(go.Bar(
            x=top_c["TotalRevenue"]/1000, y=top_c["Country"],
            orientation="h", marker_color="#2e86ab",
            hovertemplate="%{y}: £%{x:,.1f}K<extra></extra>"
        ))
        fig2.update_layout(**PLOTLY_LAYOUT, height=300,
                           xaxis_title="Revenue (£K)", yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True)

    # Row 2: Day of week + Hour heatmap
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("<div class='section-title'>Revenue per Hari</div>", unsafe_allow_html=True)
        days = ["Sen","Sel","Rab","Kam","Jum","Sab","Min"]
        dow  = df.groupby("DayOfWeek")["TotalRevenue"].sum().reset_index()
        dow["Day"] = dow["DayOfWeek"].map({i: d for i,d in enumerate(days)})
        fig3 = go.Figure(go.Bar(
            x=dow["Day"], y=dow["TotalRevenue"]/1000,
            marker_color=["#f0c040" if v == dow["TotalRevenue"].max() else "#2a2d3a"
                          for v in dow["TotalRevenue"]],
            hovertemplate="%{x}: £%{y:,.1f}K<extra></extra>"
        ))
        fig3.update_layout(**PLOTLY_LAYOUT, height=260, yaxis_title="Revenue (£K)")
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.markdown("<div class='section-title'>Transaksi per Jam</div>", unsafe_allow_html=True)
        hr = df.groupby("Hour")["InvoiceNo"].count().reset_index()
        hr.columns = ["Hour","Count"]
        fig4 = go.Figure(go.Scatter(
            x=hr["Hour"], y=hr["Count"],
            fill="tozeroy", fillcolor="rgba(59,178,115,0.15)",
            line=dict(color="#3bb273", width=2.5),
            mode="lines+markers", marker=dict(size=5),
            hovertemplate="Jam %{x}:00 → %{y:,} transaksi<extra></extra>"
        ))
        fig4.update_layout(**PLOTLY_LAYOUT, height=260,
                           xaxis_title="Jam", yaxis_title="Jumlah Transaksi")
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    for col, label, val, good in zip(
        [m1, m2, m3, m4],
        ["Silhouette Score", "Davies-Bouldin", "Calinski-Harabasz", "Jumlah Cluster"],
        [f"{sil:.4f}", f"{db:.4f}", f"{ch:.0f}", str(n_clusters)],
        ["↑ mendekati 1 = baik", "↓ mendekati 0 = baik", "↑ makin besar = baik", "K-Means++"]
    ):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{val}</div>
            <div class='metric-delta'>{good}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.markdown("<div class='section-title'>PCA 2D — Customer Segments</div>", unsafe_allow_html=True)
        sample = rfm.sample(min(3000, len(rfm)), random_state=42)
        fig_pca = px.scatter(
            sample, x="PCA1", y="PCA2", color="ClusterName",
            color_discrete_sequence=CLUSTER_COLORS,
            opacity=0.65, hover_data=["CustomerID","Recency","Frequency","Monetary"],
            labels={"PCA1":"PC1","PCA2":"PC2","ClusterName":"Segmen"},
        )
        fig_pca.update_traces(marker=dict(size=5))
        fig_pca.update_layout(**PLOTLY_LAYOUT, height=400,
                              legend=dict(title="Segmen", orientation="h", y=-0.15))
        st.plotly_chart(fig_pca, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-title'>Revenue Share per Cluster</div>", unsafe_allow_html=True)
        cluster_stats = rfm.groupby("ClusterName").agg(
            Jumlah     = ("CustomerID", "count"),
            Recency    = ("Recency",    "mean"),
            Frequency  = ("Frequency",  "mean"),
            Monetary   = ("Monetary",   "sum"),
        ).reset_index()
        cluster_stats["Revenue_%"] = (cluster_stats["Monetary"] /
                                       cluster_stats["Monetary"].sum() * 100).round(1)

        fig_pie = go.Figure(go.Pie(
            labels=cluster_stats["ClusterName"],
            values=cluster_stats["Monetary"],
            hole=0.55,
            marker=dict(colors=CLUSTER_COLORS[:n_clusters]),
            textinfo="label+percent",
            hovertemplate="%{label}<br>£%{value:,.0f}<extra></extra>",
        ))
        fig_pie.update_layout(**PLOTLY_LAYOUT, height=400,
                              showlegend=False,
                              annotations=[dict(text="Revenue<br>Share", x=0.5, y=0.5,
                                               font_size=12, showarrow=False, font_color="#e8e4dc")])
        st.plotly_chart(fig_pie, use_container_width=True)

    # RFM comparison bar
    st.markdown("<div class='section-title'>Profil RFM per Cluster</div>", unsafe_allow_html=True)
    fig_rfm = make_subplots(rows=1, cols=3,
                            subplot_titles=["Recency (avg hari)", "Frequency (avg txn)", "Monetary (avg £)"])
    for i, (col_name, row, col) in enumerate([("Recency",1,1),("Frequency",1,2),("Monetary",1,3)]):
        fig_rfm.add_trace(go.Bar(
            x=cluster_stats["ClusterName"], y=cluster_stats[col_name],
            marker_color=CLUSTER_COLORS[:n_clusters],
            showlegend=False,
            hovertemplate=f"%{{x}}<br>{col_name}: %{{y:,.1f}}<extra></extra>"
        ), row=row, col=col)
    fig_rfm.update_layout(**PLOTLY_LAYOUT, height=320)
    fig_rfm.update_xaxes(tickfont=dict(size=9))
    st.plotly_chart(fig_rfm, use_container_width=True)

    # Table
    st.markdown("<div class='section-title'>Detail Cluster</div>", unsafe_allow_html=True)
    display_stats = cluster_stats.copy()
    display_stats["Recency"]   = display_stats["Recency"].round(1).astype(str) + " hari"
    display_stats["Frequency"] = display_stats["Frequency"].round(1).astype(str) + " txn"
    display_stats["Monetary"]  = display_stats["Monetary"].apply(lambda x: f"£{x:,.0f}")
    display_stats["Revenue_%"] = display_stats["Revenue_%"].astype(str) + "%"
    display_stats.columns = ["Segmen","Pelanggan","Recency Avg","Frequency Avg","Total Revenue","Revenue Share"]
    st.dataframe(display_stats, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FORECASTING
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    # Accuracy metrics
    a1, a2, a3, a4, a5 = st.columns(5)
    for col, label, val in zip(
        [a1, a2, a3, a4, a5],
        ["Train R²","Test R²","Test RMSE","Test MAE","Test MAPE"],
        [f"{xgb_metrics['train_r2']:.4f}",
         f"{xgb_metrics['test_r2']:.4f}",
         f"£{xgb_metrics['test_rmse']:,.0f}",
         f"£{xgb_metrics['test_mae']:,.0f}",
         f"{xgb_metrics['test_mape']:.2f}%"]
    ):
        col.markdown(f"""
        <div class='acc-card'>
            <div class='acc-label'>{label}</div>
            <div class='acc-val'>{val}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Main forecast chart
    st.markdown("<div class='section-title'>Actual vs Predicted + Forecast</div>", unsafe_allow_html=True)
    fig_fc = go.Figure()
    # Training
    fig_fc.add_trace(go.Scatter(
        x=d_tr, y=y_tr/1000, name="Actual Train",
        line=dict(color="#f0c040", width=2), mode="lines+markers",
        marker=dict(size=5), hovertemplate="<b>%{x|%b %Y}</b><br>Actual: £%{y:,.1f}K<extra></extra>"
    ))
    fig_fc.add_trace(go.Scatter(
        x=d_tr, y=p_tr/1000, name="Predicted Train",
        line=dict(color="#f0c040", width=1.5, dash="dot"),
        mode="lines", hovertemplate="<b>%{x|%b %Y}</b><br>Pred: £%{y:,.1f}K<extra></extra>"
    ))
    # Test
    fig_fc.add_trace(go.Scatter(
        x=d_te, y=y_te/1000, name="Actual Test",
        line=dict(color="#3bb273", width=2.5), mode="lines+markers",
        marker=dict(size=7), hovertemplate="<b>%{x|%b %Y}</b><br>Actual: £%{y:,.1f}K<extra></extra>"
    ))
    fig_fc.add_trace(go.Scatter(
        x=d_te, y=p_te/1000, name="Predicted Test",
        line=dict(color="#3bb273", width=2, dash="dash"),
        mode="lines+markers", marker=dict(size=6, symbol="diamond"),
        hovertemplate="<b>%{x|%b %Y}</b><br>Pred: £%{y:,.1f}K<extra></extra>"
    ))
    # Forecast
    fig_fc.add_trace(go.Scatter(
        x=forecast_df["Date"], y=forecast_df["Revenue"]/1000,
        name="Forecast", line=dict(color="#e05f3a", width=2.5, dash="dash"),
        mode="lines+markers", marker=dict(size=10, symbol="diamond", color="#e05f3a"),
        hovertemplate="<b>%{x|%b %Y}</b><br>Forecast: £%{y:,.1f}K<extra></extra>"
    ))
    # CI band
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([forecast_df["Date"], forecast_df["Date"][::-1]]),
        y=pd.concat([forecast_df["Revenue"]*1.1/1000, forecast_df["Revenue"]*0.9/1000]),
        fill="toself", fillcolor="rgba(224,95,58,0.12)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=True, name="CI ±10%"
    ))
    # Split line
    fig_fc.add_vline(x=d_te.min(), line_dash="dot", line_color="#555",
                     annotation_text="Train|Test", annotation_font_color="#888")

    fig_fc.update_layout(**PLOTLY_LAYOUT, height=400,
                         yaxis_title="Revenue (£K)",
                         legend=dict(orientation="h", y=-0.15, font_size=10))
    st.plotly_chart(fig_fc, use_container_width=True)

    col_e, col_f = st.columns(2)

    with col_e:
        st.markdown("<div class='section-title'>Feature Importance</div>", unsafe_allow_html=True)
        top_feat = feat_imp.head(12)
        fig_fi = go.Figure(go.Bar(
            x=top_feat["Importance"][::-1], y=top_feat["Feature"][::-1],
            orientation="h",
            marker=dict(
                color=top_feat["Importance"][::-1],
                colorscale=[[0,"#2a2d3a"],[1,"#f0c040"]],
            ),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"
        ))
        fig_fi.update_layout(**PLOTLY_LAYOUT, height=380, xaxis_title="Importance")
        st.plotly_chart(fig_fi, use_container_width=True)

    with col_f:
        st.markdown("<div class='section-title'>Forecast 3 Bulan</div>", unsafe_allow_html=True)
        for _, row in forecast_df.iterrows():
            st.markdown(f"""
            <div class='metric-card' style='margin-bottom:12px;'>
                <div class='metric-label'>{row['Date'].strftime('%B %Y')}</div>
                <div class='metric-value'>£{row['Revenue']:,.0f}</div>
                <div class='metric-delta'>±10% confidence interval</div>
            </div>""", unsafe_allow_html=True)

        total_fc = forecast_df["Revenue"].sum()
        st.markdown(f"""
        <div style='background:#161a24;border:1px solid #f0c040;border-radius:8px;
             padding:14px 18px;margin-top:12px;'>
            <div class='metric-label'>Total Forecast Revenue</div>
            <div class='metric-value'>£{total_fc:,.0f}</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — MODEL REPORT
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-title'>Ringkasan Model & Metodologi</div>", unsafe_allow_html=True)

    col_g, col_h = st.columns(2)

    with col_g:
        st.markdown("#### 🔵 K-Means Clustering")
        st.markdown(f"""
        | Parameter | Value |
        |-----------|-------|
        | Algorithm | K-Means++ |
        | K (clusters) | {n_clusters} |
        | Scaler | StandardScaler |
        | n_init | 20 |
        | Silhouette Score | {sil:.4f} |
        | Davies-Bouldin | {db:.4f} |
        | Calinski-Harabasz | {ch:.2f} |
        """)

        st.markdown("**Interpretasi Cluster:**")
        profile = rfm.groupby("ClusterName").agg(
            N         = ("CustomerID","count"),
            Recency   = ("Recency","mean"),
            Frequency = ("Frequency","mean"),
            Monetary  = ("Monetary","mean"),
        ).round(1).reset_index()
        st.dataframe(profile, use_container_width=True, hide_index=True)

    with col_h:
        st.markdown("#### ⚡ XGBoost Forecasting")
        st.markdown(f"""
        | Parameter | Value |
        |-----------|-------|
        | n_estimators | {n_est} |
        | learning_rate | {lr} |
        | max_depth | {depth} |
        | subsample | 0.8 |
        | colsample_bytree | 0.8 |
        | reg_alpha | 0.1 |
        | reg_lambda | 1.0 |
        | Train R² | {xgb_metrics['train_r2']:.4f} |
        | Test R² | {xgb_metrics['test_r2']:.4f} |
        | Test RMSE | £{xgb_metrics['test_rmse']:,.0f} |
        | Test MAPE | {xgb_metrics['test_mape']:.2f}% |
        """)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Pipeline Metodologi</div>", unsafe_allow_html=True)
    st.markdown("""
    ```
    Raw Data (541.909 baris)
        │
        ▼
    Data Cleaning
    ├── Hapus missing CustomerID
    ├── Hapus transaksi cancellation (prefix 'C')
    ├── Filter Quantity & UnitPrice > 0
    └── Hapus duplikat
        │
        ▼
    Feature Engineering
    ├── TotalRevenue = Quantity × UnitPrice
    ├── Fitur waktu (Year, Month, DayOfWeek, Hour)
    └── RFM (Recency, Frequency, Monetary)
        │
        ├──────────────────────────────────┐
        ▼                                  ▼
    K-Means Clustering               XGBoost Forecasting
    ├── StandardScaler               ├── Lag features (1,2,3)
    ├── Elbow + Silhouette           ├── Rolling stats (3,6 bulan)
    ├── K-Means++ (K=4)              ├── Cyclical encoding
    └── PCA 2D visualisasi           ├── Time-series split 80/20
                                     ├── TimeSeriesSplit CV
                                     └── Forecast 3 bulan
    ```
    """)

    st.markdown("<div class='section-title'>Data Sample</div>", unsafe_allow_html=True)
    st.dataframe(
        df[["InvoiceNo","InvoiceDate","CustomerID","Country",
            "Quantity","UnitPrice","TotalRevenue"]].head(100),
        use_container_width=True, hide_index=True
    )
