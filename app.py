"""Interactive Stock Price & Risk Simulator (GBM + Monte Carlo)."""

from datetime import date, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

from src.data_loader import load_ko_default, fetch_yahoo_stock, prepare_stock_dataframe
from src.gbm import (
    estimate_gbm_params,
    run_gbm_simulation,
    summarize_simulation,
    run_historical_bootstrap_simulation,
)
from src.diagnostics import (
    test_normality_and_acf,
    evaluate_benchmarks,
    evaluate_seed_sensitivity,
    compute_metrics,
)

st.set_page_config(
    page_title="Stock GBM & Monte Carlo Simulator",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Stock Price & Risk Simulator — GBM & Monte Carlo")
st.caption(
    "Studi Kasus Benchmark: **The Coca-Cola Company (`KO`, 2019–2026)** · "
    "Mendukung Ticker Saham Lain (`Yahoo Finance`) & Upload CSV Pribadi"
)

with st.expander("📖 Tata Cara Penggunaan Singkat (Klik untuk buka/tutup)", expanded=False):
    st.markdown(
        """
        1. **Pilih Sumber Data di Sidebar Kiri**:
           - **Studi Kasus Default (`KO`)**: langsung memuat dataset harian Coca-Cola (`2019-12-02` s.d. `2026-11-30`) untuk mereproduksi hasil eksperimen utama.
           - **Ticker Yahoo Finance**: ketik kode saham (mis. `AAPL`, `MSFT`, `BBCA.JK`, `TLKM.JK`) lalu atur rentang tanggal.
           - **Upload CSV Sendiri**: unggah file `.csv` dengan kolom wajib `Date` dan `Adj Close` (atau `Close`).
        2. **Syarat Data**: minimal **250 hari perdagangan** (~1 tahun), disarankan **≥ 3 tahun (~750 hari)** agar estimasi parameter stabil, dengan minimal **20 hari data uji**.
        3. **Baca Hasil Secara Berurutan**: cek **Eksplorasi** $\\rightarrow$ periksa asumsi di **Diagnostik** $\\rightarrow$ amati rentang prediksi & perbandingan dengan baseline naif di **Simulasi & Evaluasi**.
        """
    )

# ================= SIDEBAR KONTROL =================
st.sidebar.header("⚙️ Sumber Data & Parameter")

source_mode = st.sidebar.radio(
    "Sumber Dataset",
    ["Studi Kasus Default: KO (2019–2026)", "Ticker Yahoo Finance", "Upload CSV Sendiri"],
)

raw_df = None
source_label = "KO (2019-12-02 s.d. 2026-11-30)"

if source_mode == "Studi Kasus Default: KO (2019–2026)":
    try:
        raw_df = load_ko_default()
    except Exception as exc:
        st.error(f"Gagal memuat dataset default KO: {exc}")
        st.stop()

elif source_mode == "Ticker Yahoo Finance":
    ticker_input = st.sidebar.text_input("Kode Ticker Saham", value="AAPL", help="Contoh: KO, AAPL, MSFT, BBCA.JK, BBRI.JK")
    c_d1, c_d2 = st.sidebar.columns(2)
    start_dt = c_d1.date_input("Dari Tanggal", value=date(2020, 1, 1))
    end_dt = c_d2.date_input("Sampai Tanggal", value=date.today())
    st.sidebar.caption("Catatan: Rentang disarankan minimal 3 tahun agar estimasi volatilitas lebih representatif.")
    if start_dt >= end_dt:
        st.error("Tanggal awal harus lebih kecil dari tanggal akhir.")
        st.stop()
    if (end_dt - start_dt).days < 365:
        st.warning("Rentang tanggal kurang dari 1 tahun kalender; jumlah hari perdagangan mungkin di bawah syarat minimal (250 hari).")

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_fetch(tkr: str, s: str, e: str) -> pd.DataFrame:
        return fetch_yahoo_stock(tkr, s, e)

    with st.spinner(f"Mengunduh data {ticker_input.upper()} dari Yahoo Finance..."):
        try:
            raw_df = _cached_fetch(ticker_input, str(start_dt), str(end_dt + timedelta(days=1)))
            source_label = f"{ticker_input.strip().upper()} ({start_dt} s.d. {end_dt})"
        except Exception as exc:
            st.error(f"Gagal mengambil data ticker '{ticker_input}': {exc}")
            st.info("Pastikan kode ticker benar, koneksi internet aktif, atau gunakan mode Upload CSV / Studi Kasus KO.")
            st.stop()

else:
    uploaded = st.sidebar.file_uploader("Unggah File CSV Saham", type=["csv"])
    st.sidebar.caption("Kolom wajib: `Date` dan `Adj Close` (atau `Close`).")
    if uploaded is None:
        st.info("Silakan unggah file CSV pada sidebar untuk memulai simulasi, atau pilih mode Studi Kasus Default (`KO`).")
        st.stop()
    try:
        raw_df = pd.read_csv(uploaded)
        source_label = f"Upload: {uploaded.name}"
    except Exception as exc:
        st.error(f"File CSV gagal dibaca: {exc}")
        st.stop()

st.sidebar.divider()
train_pct = st.sidebar.slider("Porsi Data Latih (%)", min_value=60, max_value=90, value=80, step=5)
n_sim = st.sidebar.slider("Jumlah Lintasan Monte Carlo", min_value=200, max_value=5000, value=1000, step=200)
seed_val = st.sidebar.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)
sample_show = st.sidebar.slider("Jumlah Sampel Lintasan di Grafik", min_value=20, max_value=200, value=60, step=20)

# ================= VALIDASI & PREPARASI DATA =================
try:
    df, train, test, warnings_list, meta = prepare_stock_dataframe(
        raw_df,
        train_ratio=train_pct / 100.0,
        min_rows=250,
        min_test_rows=20,
        source_label=source_label,
    )
except ValueError as exc:
    st.error(f"Validasi dataset gagal: {exc}")
    st.stop()

for w in warnings_list:
    st.warning(w)

# ================= HITUNG MODEL & DIAGNOSTIK =================
params = estimate_gbm_params(train, dt=1.0)
h_full = len(test)
paths = run_gbm_simulation(
    S0=params["S0"],
    mu=params["mu_hat"],
    sigma=params["sigma_hat"],
    horizon=h_full,
    n_sim=int(n_sim),
    seed=int(seed_val),
    dt=1.0,
)
summary = summarize_simulation(paths, test, params)
log_ret = df["Log_Return"].dropna()
diag = test_normality_and_acf(log_ret, nlags=20)
bench = evaluate_benchmarks(summary["actual"], summary["sim_median"], params["S0"], summary["dates_test"])

# Ringkasan KPI Atas
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Observasi", f"{meta['n_obs']:,}", f"{meta['n_train']} latih / {meta['n_test']} uji")
k2.metric("Harga Awal Uji (S0)", f"${params['S0']:.2f}")
k3.metric("Drift Harian (mu_hat)", f"{params['mu_hat']:.6f}", f"{params['mu_annual_pct']:.2f}% / thn")
k4.metric("Volatilitas Harian (sigma)", f"{params['sigma_hat']:.6f}", f"{params['sigma_annual_pct']:.2f}% / thn")
k5.metric("MAPE Keseluruhan", f"{bench['mape_all']:.2f}%", f"20 hari: {bench['mape_20']:.2f}%")

# ================= TABS UTAMA =================
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 1. Eksplorasi Data",
    "🔬 2. Diagnostik Asumsi GBM",
    "🎯 3. Simulasi & Evaluasi",
    "📖 4. Tata Cara, Ekstensi & Batasan",
])

with tab1:
    st.subheader(f"Eksplorasi Data — {meta['source']}")
    st.write(
        f"Periode data: **{meta['start_date']}** s.d. **{meta['end_date']}** "
        f"(**{meta['n_obs']}** observasi | Duplikat sebelum bersih: **{meta['dup_count']}** | Baris dibersihkan: **{meta['missing_before_clean']}**)"
    )

    fig_ohlc = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        row_heights=[0.72, 0.28],
        subplot_titles=("Pergerakan Harga (Candlestick OHLC & Adj Close)", "Volume Perdagangan"),
    )
    fig_ohlc.add_trace(
        go.Candlestick(x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="OHLC"),
        row=1, col=1,
    )
    fig_ohlc.add_trace(
        go.Scatter(x=df["Date"], y=df["Adj Close"], name="Adj Close", line=dict(color="#0f766e", width=1.6)),
        row=1, col=1,
    )
    fig_ohlc.add_trace(
        go.Bar(x=df["Date"], y=df["Volume"], name="Volume", marker_color="rgba(90, 127, 192, 0.55)"),
        row=2, col=1,
    )
    fig_ohlc.update_layout(height=540, template="plotly_white", hovermode="x unified", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_ohlc, use_container_width=True)

    c_t1, c_t2 = st.columns(2)
    with c_t1:
        st.markdown("**5 Data Pertama & 5 Data Terakhir**")
        st.dataframe(pd.concat([df.head(5), df.tail(5)]), use_container_width=True)
    with c_t2:
        st.markdown("**Statistik Deskriptif**")
        st.dataframe(df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].describe().round(4), use_container_width=True)

with tab2:
    st.subheader("Pemeriksaan Asumsi GBM (Normalitas & Volatilitas Konstan)")
    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Skewness", f"{diag['skewness']:.4f}")
    c_m2.metric("Excess Kurtosis", f"{diag['excess_kurtosis']:.4f}")
    c_m3.metric("Jarque-Bera", f"{diag['jb_stat']:.2f}", f"p = {diag['jb_p']:.3g}")
    c_m4.metric("Shapiro-Wilk", f"{diag['sw_stat']:.4f}", f"p = {diag['sw_p']:.3g}")

    if diag["shapiro_note"]:
        st.info(diag["shapiro_note"])

    if diag["jb_p"] < 0.05:
        st.warning(
            "Uji normalitas menolak distribusi normal (p < 0,05) dan excess kurtosis > 0 menunjukkan "
            "ekor distribusi lebih tebal (fat tails) dibanding asumsi normal murni GBM."
        )
    else:
        st.success("Uji Jarque-Bera tidak menolak normalitas log return pada taraf signifikansi 5%.")

    # Plot Log Return + Histogram vs Normal
    x_norm = np.linspace(log_ret.min(), log_ret.max(), 300)
    pdf_norm = stats.norm.pdf(x_norm, loc=diag["mean"], scale=diag["std"])

    fig_lr = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Log Return Harian r_t", "Distribusi Log Return vs Kurva Normal"),
        column_widths=[0.6, 0.4],
    )
    fig_lr.add_trace(
        go.Scatter(x=df["Date"].iloc[1:], y=log_ret, mode="lines", name="Log Return", line=dict(color="#16a34a", width=1)),
        row=1, col=1,
    )
    fig_lr.add_trace(
        go.Histogram(x=log_ret, nbinsx=50, histnorm="probability density", name="Empiris", marker_color="rgba(22, 163, 74, 0.55)"),
        row=1, col=2,
    )
    fig_lr.add_trace(
        go.Scatter(x=x_norm, y=pdf_norm, mode="lines", name="Normal Teoritis", line=dict(color="#dc2626", width=2.2)),
        row=1, col=2,
    )
    fig_lr.update_layout(height=400, template="plotly_white")
    st.plotly_chart(fig_lr, use_container_width=True)

    # QQ-Plot & ACF r^2
    osm, osr = stats.probplot(log_ret, dist="norm", fit=False)
    slope, intercept, _ = stats.probplot(log_ret, dist="norm")[1]
    lags = np.arange(1, len(diag["acf_r2"]) + 1)

    fig_diag = make_subplots(
        rows=1, cols=2,
        subplot_titles=("QQ-Plot Log Return vs Normal", "Autokorelasi Kuadrat Log Return (ACF r^2)"),
    )
    fig_diag.add_trace(
        go.Scatter(x=osm, y=osr, mode="markers", name="Kuantil Data", marker=dict(size=4, color="#16a34a", opacity=0.7)),
        row=1, col=1,
    )
    fig_diag.add_trace(
        go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Garis Normal", line=dict(color="#dc2626", width=2)),
        row=1, col=1,
    )
    fig_diag.add_trace(
        go.Bar(x=lags, y=diag["acf_r2"], name="ACF r^2", marker_color="#7c3aed"),
        row=1, col=2,
    )
    fig_diag.add_hline(y=diag["conf_bound"], line_dash="dash", line_color="#dc2626", row=1, col=2)
    fig_diag.add_hline(y=-diag["conf_bound"], line_dash="dash", line_color="#dc2626", row=1, col=2)
    fig_diag.update_layout(height=390, template="plotly_white")
    st.plotly_chart(fig_diag, use_container_width=True)

    r_test = test["Log_Return"].dropna()
    comp_df = pd.DataFrame([
        {"Bagian": f"Data Latih ({train_pct}%)", "Jumlah Return": params["n_train_returns"], "Rata-rata Harian": round(params["r_bar"], 6), "Std Harian": round(params["sigma_hat"], 6)},
        {"Bagian": f"Data Uji ({100 - train_pct}%)", "Jumlah Return": int(len(r_test)), "Rata-rata Harian": round(float(r_test.mean()), 6), "Std Harian": round(float(r_test.std(ddof=1)), 6)},
    ])
    st.markdown("**Perbandingan Statistik Log Return Data Latih vs Data Uji** *(data uji hanya untuk diagnosis pasca-simulasi)*")
    st.dataframe(comp_df, use_container_width=True)

with tab3:
    st.subheader(f"Simulasi Monte Carlo ({n_sim:,} Lintasan, Horizon {h_full} Hari)")

    dates_str = pd.to_datetime(summary["dates_test"]).strftime("%Y-%m-%d").tolist()
    fig_mc = make_subplots(
        rows=1, cols=2,
        column_widths=[0.68, 0.32],
        subplot_titles=(f"Lintasan Simulasi GBM vs Aktual (Seed={seed_val})", f"Distribusi Harga Akhir (Hari ke-{h_full})"),
    )
    fig_mc.add_trace(
        go.Scatter(
            x=dates_str + dates_str[::-1],
            y=list(summary["ci_high"]) + list(summary["ci_low"])[::-1],
            fill="toself",
            fillcolor="rgba(250, 204, 21, 0.25)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Interval Prediksi 95%",
            hoverinfo="skip",
        ),
        row=1, col=1,
    )
    for j in range(min(sample_show, int(n_sim))):
        fig_mc.add_trace(
            go.Scatter(
                x=dates_str,
                y=summary["sim_prices"][:, j],
                mode="lines",
                line=dict(color="steelblue", width=0.8),
                opacity=0.22,
                name="Sampel Lintasan" if j == 0 else None,
                legendgroup="sampel",
                showlegend=(j == 0),
                hoverinfo="skip",
            ),
            row=1, col=1,
        )
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["sim_mean"], mode="lines", name="Rata-rata Simulasi", line=dict(color="#ea580c", width=2)), row=1, col=1)
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["sim_median"], mode="lines", name="Median Simulasi", line=dict(color="#dc2626", width=2.2, dash="dash")), row=1, col=1)
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["actual"], mode="lines", name="Harga Aktual", line=dict(color="#0f172a", width=2.4)), row=1, col=1)

    fig_mc.add_trace(
        go.Histogram(y=summary["sim_prices"][-1, :], nbinsy=35, name="Distribusi Akhir", marker_color="rgba(70,130,180,0.7)", showlegend=False),
        row=1, col=2,
    )
    fig_mc.add_hline(y=float(summary["sim_mean"][-1]), line_color="#ea580c", line_width=2, row=1, col=2)
    fig_mc.add_hline(y=float(summary["sim_median"][-1]), line_color="#dc2626", line_dash="dash", line_width=2, row=1, col=2)
    fig_mc.add_hline(y=float(summary["actual"][-1]), line_color="#0f172a", line_width=2.2, annotation_text=f"Aktual: {summary['actual'][-1]:.2f}", row=1, col=2)
    fig_mc.update_layout(height=470, template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig_mc, use_container_width=True)

    c_s1, c_s2, c_s3, c_s4 = st.columns(4)
    c_s1.metric("Mean Akhir Simulasi", f"${summary['sim_mean'][-1]:.2f}", f"Teoritis: ${summary['mean_theoretical_end']:.2f}")
    c_s2.metric("Median Akhir Simulasi", f"${summary['sim_median'][-1]:.2f}", f"Teoritis: ${summary['median_theoretical_end']:.2f}")
    c_s3.metric("Cakupan PI 95%", f"{summary['coverage_95']:.2f}%", f"20 hari: {summary['coverage_20']:.2f}%")
    c_s4.metric("Posisi Aktual Akhir", f"Persentil {summary['final_percentile']:.1f}", f"Aktual: ${summary['actual'][-1]:.2f}")

    c_ev1, c_ev2 = st.columns(2)
    with c_ev1:
        st.markdown("**Evaluasi GBM vs Pembanding Naif (`S0`)**")
        st.dataframe(bench["eval_table"], use_container_width=True)
    with c_ev2:
        st.markdown("**Evaluasi Median Simulasi per Sub-Periode Uji**")
        st.dataframe(bench["period_table"], use_container_width=True)

    # Fokus 20 hari pertama
    k20 = min(20, h_full)
    fig_20 = go.Figure()
    fig_20.add_trace(
        go.Scatter(
            x=dates_str[:k20] + dates_str[:k20][::-1],
            y=list(summary["ci_high"][:k20]) + list(summary["ci_low"][:k20])[::-1],
            fill="toself",
            fillcolor="rgba(250, 204, 21, 0.25)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Interval Prediksi 95%",
        )
    )
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["sim_mean"][:k20], mode="lines", name="Rata-rata Simulasi", line=dict(color="#ea580c", width=2)))
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["sim_median"][:k20], mode="lines", name="Median Simulasi", line=dict(color="#dc2626", width=2, dash="dash")))
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["actual"][:k20], mode="lines+markers", name="Harga Aktual", line=dict(color="#0f172a", width=2.4)))
    fig_20.update_layout(title=f"Zoom Horizon Pendek: {k20} Hari Perdagangan Pertama", height=360, template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig_20, use_container_width=True)

    st.markdown("**Uji Sensitivitas terhadap Variasi Seed (100 Seed)**")
    if st.button("Jalankan Uji Sensitivitas 100 Seed"):
        with st.spinner("Menjalankan 100 simulasi dengan seed 1..100..."):
            sens = evaluate_seed_sensitivity(
                params["S0"], params["mu_hat"], params["sigma_hat"], summary["actual"], n_sim=int(n_sim)
            )
        st.success(
            f"MAPE 20 hari (100 seed): min **{sens['mape_20_min']:.2f}%** | rata-rata **{sens['mape_20_mean']:.2f}%** | maks **{sens['mape_20_max']:.2f}%**\n\n"
            f"MAPE seluruh uji (100 seed): min **{sens['mape_all_min']:.2f}%** | rata-rata **{sens['mape_all_mean']:.2f}%** | maks **{sens['mape_all_max']:.2f}%**"
        )

with tab4:
    st.subheader("Tata Cara Penggunaan, Ekstensi Metode & Batasan")
    st.markdown(
        """
        ### Panduan Lengkap Penggunaan
        1. **Memakai Studi Kasus Coca-Cola (`KO`)**:
           - Pilih **Studi Kasus Default: KO (2019–2026)** untuk melihat reproduksi penuh hasil laporan (*1.758 observasi, 80% latih / 20% uji*).
        2. **Memakai Saham Lain dari Yahoo Finance**:
           - Pilih **Ticker Yahoo Finance**, masukkan ticker (contoh bursa AS: `KO`, `AAPL`, `MSFT`; bursa Indonesia akhiran `.JK`: `BBCA.JK`, `BBRI.JK`, `TLKM.JK`).
           - Atur rentang tanggal **minimal 1 tahun (≥ 250 hari perdagangan)**, idealnya **≥ 3 tahun** agar estimasi drift dan volatilitas tidak bias sesaat.
        3. **Mengunggah Dataset CSV Sendiri**:
           - Pastikan CSV memiliki kolom **`Date`** dan **`Adj Close`** (atau minimal **`Close`**).
           - Sistem otomatis mengurutkan tanggal secara kronologis, menghapus duplikat/nilai kosong, dan memastikan harga bernilai positif.

        ### Perbandingan Tambahan: GBM Standar vs Historical Bootstrap & VaR 95%
        Sebagai ekstensi dari keterbatasan asumsi normal pada GBM standar, bagian di bawah menyampling langsung *log return* historis data latih (*Historical Bootstrap*) agar karakteristik ekor tebal (*fat tails*) ikut terbawa.
        """
    )

    boot_paths = run_historical_bootstrap_simulation(
        S0=params["S0"],
        r_train=train["Log_Return"],
        horizon=h_full,
        n_sim=int(n_sim),
        seed=int(seed_val),
    )
    boot_prices = boot_paths[1:, :]
    boot_med = np.median(boot_prices, axis=1)
    boot_low = np.percentile(boot_prices, 2.5, axis=1)
    boot_high = np.percentile(boot_prices, 97.5, axis=1)
    b_mae, b_rmse, b_mape = compute_metrics(summary["actual"], boot_med)
    b_cov = float(np.mean((summary["actual"] >= boot_low) & (summary["actual"] <= boot_high)) * 100.0)
    var_95_daily = float(np.percentile(train["Log_Return"].dropna(), 5.0) * 100.0)

    ext_df = pd.DataFrame([
        {"Metode": "GBM Standar (Normal)", "MAE (USD)": round(bench["mae_all"], 4), "RMSE (USD)": round(bench["rmse_all"], 4), "MAPE (%)": round(bench["mape_all"], 4), "Cakupan PI 95% (%)": round(summary["coverage_95"], 2)},
        {"Metode": "Historical Bootstrap (Empiris)", "MAE (USD)": round(b_mae, 4), "RMSE (USD)": round(b_rmse, 4), "MAPE (%)": round(b_mape, 4), "Cakupan PI 95% (%)": round(b_cov, 2)},
    ])
    st.dataframe(ext_df, use_container_width=True)
    st.info(
        f"**Value at Risk (VaR 95% harian data latih):** `{var_95_daily:.2f}%` "
        f"(dalam 5% hari terburuk secara historis, penurunan harian melebihi `{abs(var_95_daily):.2f}%`)."
    )

    st.warning(
        "**Batasan Penting:** Model GBM mengasumsikan *drift* dan volatilitas konstan. Aplikasi ini dirancang untuk "
        "eksplorasi risiko, pemetaan skenario, dan edukasi pemodelan stokastik — **bukan rekomendasi investasi**."
    )
