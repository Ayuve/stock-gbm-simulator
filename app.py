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
    page_title="Simulasi Harga & Risiko Saham (GBM & Monte Carlo)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
        overflow-x: clip !important;
        max-width: 100% !important;
      }
      .stDataFrame, [data-testid="stPlotlyChart"] {
        max-width: 100% !important;
      }
      [data-testid="stMainBlockContainer"] {
        max-width: 1120px;
        padding-left: 1.4rem;
        padding-right: 1.4rem;
        margin: 0 auto;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_price(val: float, currency_prefix: str) -> str:
    """Format price according to USD ($) or IDR (Rp) convention."""
    if currency_prefix == "Rp":
        return f"Rp{val:,.0f}"
    return f"{currency_prefix}{val:,.2f}"


st.title("Simulasi Harga dan Risiko Saham (GBM & Monte Carlo)")
st.caption(
    "Studi kasus acuan: **The Coca-Cola Company (`NYSE: KO`, 2019–2026)**. "
    "Mendukung analisis saham lain melalui **Yahoo Finance** maupun unggah berkas **CSV**."
)

with st.expander("Panduan Singkat Penggunaan Aplikasi", expanded=False):
    st.markdown(
        """
        1. **Pilih Sumber Data pada Sidebar Kiri**:
           - **Studi Kasus Acuan (`KO`)**: memuat dataset harian Coca-Cola (`2019-12-02` s.d. `2026-11-30`) secara langsung tanpa koneksi internet.
           - **Ambil Data Online (`Yahoo Finance`)**: pilih saham populer atau masukkan kode ticker (contoh AS: `AAPL`, `MSFT`; bursa Indonesia akhiran `.JK`: `BBCA.JK`, `TLKM.JK`) beserta rentang tanggal.
           - **Unggah Berkas CSV**: unggah data historis saham berformat `.csv` yang memuat kolom wajib `Date` dan `Adj Close` (atau `Close`).
        2. **Ketentuan Dataset**: jumlah observasi minimal **250 hari perdagangan** (sekitar 1 tahun), disarankan **≥ 3 tahun (~750 hari)**, dengan panjang data uji minimal **20 hari perdagangan**.
        3. **Parameter Simulasi**: proporsi data latih (`80%`), jumlah lintasan (`1.000`), dan *seed* (`42`) telah disetel ke nilai standar serta dapat disesuaikan pada menu **Pengaturan Lanjutan**.
        """
    )

# ================= SIDEBAR =================
st.sidebar.header("1. Sumber Data Saham")

source_mode = st.sidebar.radio(
    "Pilih Sumber Dataset",
    [
        "Studi Kasus Acuan: Coca-Cola (KO)",
        "Ambil Data Online (Yahoo Finance)",
        "Unggah Berkas CSV Sendiri",
    ],
    help="Gunakan studi kasus acuan KO untuk mereproduksi hasil eksperimen utama.",
)

raw_df = None
source_label = "Coca-Cola (KO) · 2019-12-02 s.d. 2026-11-30"
currency_prefix = "$"

if source_mode == "Studi Kasus Acuan: Coca-Cola (KO)":
    try:
        raw_df = load_ko_default()
        st.sidebar.success("Dataset acuan KO (1.758 observasi) siap digunakan.")
    except Exception as exc:
        st.error(f"Gagal memuat dataset default KO: {exc}")
        st.stop()

elif source_mode == "Ambil Data Online (Yahoo Finance)":
    preset_map = {
        "Apple Inc. (AAPL)": "AAPL",
        "Microsoft Corp. (MSFT)": "MSFT",
        "Bank Central Asia (BBCA.JK)": "BBCA.JK",
        "Telkom Indonesia (TLKM.JK)": "TLKM.JK",
        "Masukkan Kode Ticker Lain": "",
    }
    preset_choice = st.sidebar.selectbox("Pilih Saham atau Masukkan Ticker", list(preset_map.keys()))
    if preset_choice == "Masukkan Kode Ticker Lain":
        ticker_input = st.sidebar.text_input(
            "Kode Ticker Saham",
            value="BBRI.JK",
            help="Gunakan simbol Yahoo Finance, misalnya KO, AAPL, atau BBCA.JK untuk saham Bursa Efek Indonesia.",
        )
    else:
        ticker_input = preset_map[preset_choice]

    c_d1, c_d2 = st.sidebar.columns(2)
    start_dt = c_d1.date_input("Tanggal Awal", value=date(2020, 1, 1))
    end_dt = c_d2.date_input("Tanggal Akhir", value=date.today())
    st.sidebar.caption("Rentang waktu disarankan minimal 3 tahun agar estimasi parameter drift dan volatilitas lebih stabil.")

    if start_dt >= end_dt:
        st.error("Tanggal awal harus lebih kecil daripada tanggal akhir.")
        st.stop()
    if (end_dt - start_dt).days < 365:
        st.warning("Rentang tanggal kurang dari 1 tahun kalender; jumlah hari perdagangan berpotensi di bawah batas minimal 250 observasi.")

    if ticker_input.strip().upper().endswith(".JK"):
        currency_prefix = "Rp"

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_fetch(tkr: str, s: str, e: str) -> pd.DataFrame:
        return fetch_yahoo_stock(tkr, s, e)

    with st.spinner(f"Mengunduh data historis {ticker_input.upper()} dari Yahoo Finance..."):
        try:
            raw_df = _cached_fetch(ticker_input, str(start_dt), str(end_dt + timedelta(days=1)))
            source_label = f"{ticker_input.strip().upper()} ({start_dt} s.d. {end_dt})"
        except Exception as exc:
            st.error(f"Gagal mengunduh data untuk ticker '{ticker_input}': {exc}")
            st.info("Periksa kembali kode ticker dan koneksi internet, atau gunakan mode unggah CSV / studi kasus KO.")
            st.stop()

else:
    uploaded = st.sidebar.file_uploader("Pilih Berkas CSV", type=["csv"])
    st.sidebar.caption(
        "Berkas CSV wajib memiliki kolom `Date` serta `Adj Close` atau `Close`, dengan minimal 250 baris observasi harian."
    )
    if uploaded is None:
        st.info("Unggah berkas CSV pada sidebar kiri atau pilih Studi Kasus Acuan Coca-Cola (KO) untuk memulai.")
        st.stop()
    try:
        raw_df = pd.read_csv(uploaded)
        source_label = f"Berkas CSV: {uploaded.name}"
        if st.sidebar.checkbox("Gunakan format mata uang Rupiah (Rp)", value=False):
            currency_prefix = "Rp"
    except Exception as exc:
        st.error(f"Berkas CSV gagal dibaca: {exc}")
        st.stop()

st.sidebar.divider()
st.sidebar.header("2. Pengaturan Simulasi")
with st.sidebar.expander("Pengaturan Lanjutan (Opsional)", expanded=False):
    train_pct = st.slider(
        "Proporsi Data Latih (%)",
        min_value=60,
        max_value=90,
        value=80,
        step=5,
        help="Persentase data historis awal untuk estimasi parameter; sisanya digunakan sebagai data uji.",
    )
    n_sim = st.slider(
        "Jumlah Lintasan Monte Carlo",
        min_value=200,
        max_value=5000,
        value=1000,
        step=200,
        help="Jumlah skenario pergerakan harga acak yang disimulasikan (nilai standar: 1.000).",
    )
    seed_val = st.number_input(
        "Random Seed",
        min_value=0,
        max_value=99999,
        value=42,
        step=1,
        help="Bilangan pengacak tetap agar hasil simulasi dapat direproduksi ulang (nilai standar: 42).",
    )
    sample_show = st.slider(
        "Jumlah Sampel Lintasan pada Grafik",
        min_value=20,
        max_value=200,
        value=60,
        step=20,
        help="Membatasi jumlah garis lintasan individual yang ditampilkan agar grafik tetap terbaca jelas.",
    )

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

# Ringkasan Hasil Analisis
actual_end = float(summary["actual"][-1])
pred_low_end = float(summary["ci_low"][-1])
pred_high_end = float(summary["ci_high"][-1])
in_band_txt = "berada di dalam" if pred_low_end <= actual_end <= pred_high_end else "berada di luar"
naive_all_mape = float(bench["eval_table"].iloc[3]["MAPE (%)"])
cmp_txt = (
    f"lebih rendah dibandingkan pembanding naif ({naive_all_mape:.2f}%)"
    if bench["mape_all"] < naive_all_mape
    else f"lebih tinggi dibandingkan pembanding naif ({naive_all_mape:.2f}%) akibat perubahan laju tren pada periode uji"
)

st.info(
    f"**Ringkasan Hasil ({source_label}):** Berdasarkan **{meta['n_train']:,} observasi data latih**, model mengestimasi drift "
    f"tahunan sebesar **{params['mu_annual_pct']:+.2f}%** dan volatilitas tahunan **{params['sigma_annual_pct']:.2f}%**. "
    f"Pada periode uji sepanjang **{meta['n_test']:,} hari perdagangan** dari harga awal **{fmt_price(params['S0'], currency_prefix)}**, "
    f"harga aktual akhir (**{fmt_price(actual_end, currency_prefix)}**) {in_band_txt} interval prediksi 95% "
    f"(**{fmt_price(pred_low_end, currency_prefix)} – {fmt_price(pred_high_end, currency_prefix)}**) dengan MAPE keseluruhan "
    f"**{bench['mape_all']:.2f}%** ({cmp_txt})."
)

# 5 KPI Utama
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Jumlah Observasi",
    f"{meta['n_obs']:,} hari",
    f"{meta['n_train']} latih · {meta['n_test']} uji",
    help="Total hari perdagangan pada dataset bersih setelah pembagian kronologis.",
)
k2.metric(
    "Harga Awal Uji (S0)",
    fmt_price(params["S0"], currency_prefix),
    f"{str(train['Date'].iloc[-1].date())}",
    help="Nilai Adj Close pada hari perdagangan terakhir data latih.",
)
k3.metric(
    "Drift Tahunan",
    f"{params['mu_annual_pct']:+.2f}%",
    f"Harian: {params['mu_hat']:.6f}",
    help="Estimasi laju pertumbuhan rata-rata (mu_hat = r_bar + 0,5 * sigma^2; disetahunkan x 252).",
)
k4.metric(
    "Volatilitas Tahunan",
    f"{params['sigma_annual_pct']:.2f}%",
    f"Harian: {params['sigma_hat']:.6f}",
    help="Simpangan baku log return data latih (disetahunkan x sqrt(252)).",
)
k5.metric(
    "MAPE Keseluruhan",
    f"{bench['mape_all']:.2f}%",
    f"20 hari awal: {bench['mape_20']:.2f}%",
    help="Mean Absolute Percentage Error antara median simulasi dan harga aktual data uji.",
)

# ================= TABS UTAMA =================
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Simulasi & Evaluasi Prediksi",
    "2. Eksplorasi Data & Harga Historis",
    "3. Diagnostik Asumsi Model",
    "4. Panduan, Ekstensi & Keterbatasan",
])

with tab1:
    st.subheader(f"Simulasi Monte Carlo GBM ({n_sim:,} Lintasan, Horizon {h_full} Hari)")
    st.markdown(
        "**Keterangan Grafik:** Panel kiri menampilkan lintasan simulasi (*biru tipis*), rata-rata simulasi (*oranye*), "
        "median simulasi (*merah putus-putus*), dan interval prediksi 95% (*area kuning*, persentil 2,5%–97,5%). "
        "Panel kanan memperlihatkan distribusi harga akhir pada hari uji terakhir dibandingkan dengan harga aktual (*garis putih*)."
    )

    dates_str = pd.to_datetime(summary["dates_test"]).strftime("%Y-%m-%d").tolist()

    # Grafik 3 (Selaras dengan Notebook Sel 14)
    fig_mc = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.66, 0.34],
        horizontal_spacing=0.10,
        subplot_titles=(
            "Lintasan Simulasi Monte Carlo GBM",
            f"Distribusi Harga Akhir (Hari ke-{h_full})",
        ),
    )
    fig_mc.add_trace(
        go.Scatter(
            x=dates_str + dates_str[::-1],
            y=list(summary["ci_high"]) + list(summary["ci_low"])[::-1],
            fill="toself",
            fillcolor="rgba(250, 204, 21, 0.22)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Interval Prediksi 95%",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    for j in range(min(sample_show, int(n_sim))):
        fig_mc.add_trace(
            go.Scatter(
                x=dates_str,
                y=summary["sim_prices"][:, j],
                mode="lines",
                line=dict(color="#60a5fa", width=0.8),
                opacity=0.20,
                name="Sampel Lintasan" if j == 0 else None,
                legendgroup="sampel",
                showlegend=(j == 0),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["sim_mean"], mode="lines", name="Rata-rata Simulasi", line=dict(color="#fb923c", width=2.2)), row=1, col=1)
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["sim_median"], mode="lines", name="Median Simulasi", line=dict(color="#f43f5e", width=2.2, dash="dash")), row=1, col=1)

    fig_mc.add_trace(
        go.Histogram(y=summary["sim_prices"][-1, :], nbinsy=35, name="Frekuensi Lintasan", marker_color="rgba(96, 165, 250, 0.65)", showlegend=False),
        row=1,
        col=2,
    )
    fig_mc.add_hline(y=float(summary["sim_mean"][-1]), line_color="#fb923c", line_width=2.0, row=1, col=2)
    fig_mc.add_hline(y=float(summary["sim_median"][-1]), line_color="#f43f5e", line_dash="dash", line_width=2.0, row=1, col=2)
    fig_mc.add_hline(
        y=actual_end,
        line_color="#f8fafc",
        line_width=2.2,
        annotation_text=f"Aktual: {fmt_price(actual_end, currency_prefix)}",
        annotation_position="top right",
        row=1,
        col=2,
    )
    fig_mc.update_layout(
        height=490,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        margin=dict(t=95, b=50, l=55, r=25),
    )
    fig_mc.update_annotations(font_size=13)
    fig_mc.update_xaxes(title_text="Tanggal Periode Uji", row=1, col=1)
    fig_mc.update_yaxes(title_text="Harga Simulasi", row=1, col=1)
    fig_mc.update_xaxes(title_text="Frekuensi Lintasan", row=1, col=2)
    st.plotly_chart(fig_mc, use_container_width=True)

    c_s1, c_s2, c_s3, c_s4 = st.columns(4)
    c_s1.metric("Mean Harga Akhir", fmt_price(float(summary["sim_mean"][-1]), currency_prefix), f"Teoretis: {fmt_price(summary['mean_theoretical_end'], currency_prefix)}")
    c_s2.metric("Median Harga Akhir", fmt_price(float(summary["sim_median"][-1]), currency_prefix), f"Teoretis: {fmt_price(summary['median_theoretical_end'], currency_prefix)}")
    c_s3.metric("Cakupan Zona 95%", f"{summary['coverage_95']:.2f}%", f"20 hari awal: {summary['coverage_20']:.2f}%")
    c_s4.metric("Posisi Aktual Akhir", f"Pers. ke-{summary['final_percentile']:.1f}", f"Aktual: {fmt_price(actual_end, currency_prefix)}")

    # Grafik 4 (Selaras dengan Notebook Sel 17)
    st.markdown("### Perbandingan Harga Aktual vs Hasil Simulasi dan Error Harian (APE %)")
    st.markdown(
        "**Keterangan Grafik:** Panel atas membandingkan harga aktual (*garis putih*) terhadap median simulasi (*merah putus-putus*), "
        "rata-rata simulasi (*oranye titik-titik*), serta interval prediksi 95% (*area kuning*). Panel bawah menunjukkan perkembangan "
        "*Absolute Percentage Error* (APE) harian beserta rata-rata MAPE keseluruhan (*garis merah putus-putus*)."
    )

    fig_eval = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            "Harga Aktual vs Hasil Simulasi Monte Carlo GBM",
            "Perkembangan Error Persentase Harian (APE %)",
        ),
    )
    fig_eval.add_trace(
        go.Scatter(
            x=dates_str + dates_str[::-1],
            y=list(summary["ci_high"]) + list(summary["ci_low"])[::-1],
            fill="toself",
            fillcolor="rgba(250, 204, 21, 0.20)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Interval Prediksi 95%",
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig_eval.add_trace(go.Scatter(x=dates_str, y=summary["actual"], mode="lines", name="Harga Aktual (Data Uji)", line=dict(color="#f8fafc", width=2.4)), row=1, col=1)
    fig_eval.add_trace(go.Scatter(x=dates_str, y=summary["sim_median"], mode="lines", name="Median Simulasi GBM", line=dict(color="#f43f5e", width=2.0, dash="dash")), row=1, col=1)
    fig_eval.add_trace(go.Scatter(x=dates_str, y=summary["sim_mean"], mode="lines", name="Rata-rata Simulasi GBM", line=dict(color="#fb923c", width=1.8, dash="dot")), row=1, col=1)

    fig_eval.add_trace(go.Scatter(x=dates_str, y=summary["ape_daily"], mode="lines", name="APE Harian (%)", line=dict(color="#a78bfa", width=1.6)), row=2, col=1)
    fig_eval.add_hline(
        y=float(bench["mape_all"]),
        line_color="#f43f5e",
        line_dash="dash",
        line_width=1.4,
        annotation_text=f"Rata-rata MAPE = {bench['mape_all']:.2f}%",
        annotation_position="top left",
        row=2,
        col=1,
    )
    fig_eval.update_layout(
        height=600,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0),
        margin=dict(t=90, b=50, l=55, r=25),
    )
    fig_eval.update_annotations(font_size=13)
    fig_eval.update_yaxes(title_text="Harga Adj Close", row=1, col=1)
    fig_eval.update_yaxes(title_text="Error (%)", row=2, col=1)
    fig_eval.update_xaxes(title_text="Tanggal", row=2, col=1)
    st.plotly_chart(fig_eval, use_container_width=True)

    st.markdown("**Evaluasi Akurasi GBM vs Pembanding Naif (`S0`)**")
    st.dataframe(bench["eval_table"], use_container_width=True, hide_index=True)

    st.markdown("**Evaluasi Median Simulasi per Sub-Periode Data Uji**")
    st.dataframe(bench["period_table"], use_container_width=True, hide_index=True)

    # Grafik 6 (Selaras dengan Notebook Sel 19g)
    k20 = min(20, h_full)
    st.markdown(f"### Evaluasi Horizon Pendek: {k20} Hari Perdagangan Pertama")
    fig_20 = go.Figure()
    fig_20.add_trace(
        go.Scatter(
            x=dates_str[:k20] + dates_str[:k20][::-1],
            y=list(summary["ci_high"][:k20]) + list(summary["ci_low"][:k20])[::-1],
            fill="toself",
            fillcolor="rgba(250, 204, 21, 0.22)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Interval Prediksi 95%",
        )
    )
    for j in range(min(sample_show, int(n_sim))):
        fig_20.add_trace(
            go.Scatter(
                x=dates_str[:k20],
                y=summary["sim_prices"][:k20, j],
                mode="lines",
                line=dict(color="#60a5fa", width=0.8),
                opacity=0.18,
                name="Lintasan Simulasi" if j == 0 else None,
                legendgroup="sampel20",
                showlegend=(j == 0),
                hoverinfo="skip",
            )
        )
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["sim_mean"][:k20], mode="lines", name="Rata-rata Simulasi", line=dict(color="#fb923c", width=2.0)))
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["sim_median"][:k20], mode="lines", name="Median Simulasi", line=dict(color="#f43f5e", width=2.0, dash="dash")))
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["actual"][:k20], mode="lines+markers", name="Harga Aktual", line=dict(color="#f8fafc", width=2.4), marker=dict(size=5)))
    fig_20.update_layout(
        title=dict(text=f"Simulasi dan Harga Aktual pada {k20} Hari Perdagangan Pertama", x=0, y=0.97),
        xaxis_title="Tanggal",
        yaxis_title="Harga Adj Close",
        height=430,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0),
        margin=dict(t=95, b=50, l=55, r=25),
    )
    st.plotly_chart(fig_20, use_container_width=True)

with tab2:
    st.subheader(f"Eksplorasi Data & Pergerakan Harga Historis — {meta['source']}")
    first_p = float(df["Adj Close"].iloc[0])
    last_p = float(df["Adj Close"].iloc[-1])
    total_chg_pct = ((last_p - first_p) / first_p) * 100.0
    st.write(
        f"Periode dataset: **{meta['start_date']}** s.d. **{meta['end_date']}** (**{meta['n_obs']:,}** observasi | "
        f"Duplikat sebelum bersih: **{meta['dup_count']}** | Baris dibersihkan: **{meta['missing_before_clean']}**). "
        f"Harga `Adj Close` bergerak dari **{fmt_price(first_p, currency_prefix)}** menjadi **{fmt_price(last_p, currency_prefix)}** "
        f"({total_chg_pct:+.2f}%)."
    )

    # Grafik Interaktif 1 (Selaras dengan Notebook Sel 21, tanpa tumpang tindih tombol/legenda/judul)
    fig_ohlc = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.50, 0.22, 0.28],
        subplot_titles=("Harga Saham (OHLC) & Adj Close", "Volume Perdagangan", "Log Return Harian"),
    )
    fig_ohlc.add_trace(
        go.Candlestick(x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="OHLC"),
        row=1,
        col=1,
    )
    fig_ohlc.add_trace(
        go.Scatter(x=df["Date"], y=df["Adj Close"], name="Adj Close", line=dict(color="#38bdf8", width=1.6)),
        row=1,
        col=1,
    )
    fig_ohlc.add_trace(
        go.Bar(x=df["Date"], y=df["Volume"], name="Volume", marker_color="rgba(96, 165, 250, 0.65)"),
        row=2,
        col=1,
    )
    fig_ohlc.add_trace(
        go.Scatter(x=df["Date"].iloc[1:], y=log_ret, name="Log Return", line=dict(color="#4ade80", width=1.0)),
        row=3,
        col=1,
    )
    fig_ohlc.update_layout(
        height=730,
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.13, xanchor="left", x=0),
        margin=dict(t=135, b=50, l=55, r=25),
    )
    fig_ohlc.update_annotations(font_size=13)
    fig_ohlc.update_xaxes(
        rangeselector=dict(
            y=1.04,
            yanchor="bottom",
            x=0,
            xanchor="left",
            bgcolor="#1e293b",
            activecolor="#0f766e",
            font=dict(color="#f1f5f9", size=11),
            buttons=[
                dict(count=6, label="6B", step="month", stepmode="backward"),
                dict(count=1, label="1T", step="year", stepmode="backward"),
                dict(count=3, label="3T", step="year", stepmode="backward"),
                dict(step="all", label="Semua"),
            ],
        ),
        row=1,
        col=1,
    )
    fig_ohlc.update_xaxes(rangeslider_visible=True, rangeslider_thickness=0.05, row=3, col=1)
    st.plotly_chart(fig_ohlc, use_container_width=True)

    with st.expander("Tabel Data Sampel & Statistik Deskriptif"):
        st.markdown("**5 Data Pertama & 5 Data Terakhir**")
        st.dataframe(pd.concat([df.head(5), df.tail(5)]), use_container_width=True, hide_index=True)
        st.markdown("**Statistik Deskriptif Harga & Volume**")
        st.dataframe(df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].describe().round(4), use_container_width=True)

with tab3:
    st.subheader("Diagnostik Asumsi Model Geometric Brownian Motion")
    st.markdown(
        "**Keterangan:** Model GBM mengasumsikan *log return* harian berdistribusi normal dan memiliki volatilitas konstan. "
        "Pengujian di bawah memeriksa kesesuaian kedua asumsi tersebut melalui statistik *skewness*, *excess kurtosis*, "
        "uji Jarque-Bera dan Shapiro-Wilk, QQ-plot, serta autokorelasi kuadrat *log return* (ACF $r_t^2$)."
    )

    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Skewness", f"{diag['skewness']:.4f}")
    c_m2.metric("Excess Kurtosis", f"{diag['excess_kurtosis']:.4f}")
    c_m3.metric("Jarque-Bera", f"{diag['jb_stat']:.2f}", f"p = {diag['jb_p']:.3g}")
    c_m4.metric("Shapiro-Wilk", f"{diag['sw_stat']:.4f}", f"p = {diag['sw_p']:.3g}")

    if diag["shapiro_note"]:
        st.info(diag["shapiro_note"])

    if diag["jb_p"] < 0.05:
        st.warning(
            "Uji normalitas menolak distribusi normal (p < 0,05) dan excess kurtosis bernilai positif, "
            "yang mengindikasikan distribusi berekor tebal (fat tails) dibanding asumsi normal murni pada GBM."
        )
    else:
        st.success("Uji Jarque-Bera tidak menolak asumsi normalitas log return pada taraf signifikansi 5%.")

    # Grafik 2 (Selaras dengan Notebook Sel 7)
    x_norm = np.linspace(log_ret.min(), log_ret.max(), 300)
    pdf_norm = stats.norm.pdf(x_norm, loc=diag["mean"], scale=diag["std"])

    fig_lr = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.10,
        subplot_titles=("Log Return Harian", "Distribusi vs Kurva Normal"),
        column_widths=[0.58, 0.42],
    )
    fig_lr.add_trace(
        go.Scatter(x=df["Date"].iloc[1:], y=log_ret, mode="lines", name="Log Return", line=dict(color="#4ade80", width=1)),
        row=1,
        col=1,
    )
    fig_lr.add_trace(
        go.Histogram(x=log_ret, nbinsx=50, histnorm="probability density", name="Data Log Return", marker_color="rgba(74, 222, 128, 0.55)"),
        row=1,
        col=2,
    )
    fig_lr.add_trace(
        go.Scatter(x=x_norm, y=pdf_norm, mode="lines", name="Kurva Normal", line=dict(color="#f43f5e", width=2.2)),
        row=1,
        col=2,
    )
    fig_lr.update_layout(
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        margin=dict(t=90, b=50, l=55, r=25),
    )
    fig_lr.update_annotations(font_size=13)
    fig_lr.update_xaxes(title_text="Tanggal", row=1, col=1)
    fig_lr.update_yaxes(title_text="Log Return", row=1, col=1)
    fig_lr.update_xaxes(title_text="Log Return", row=1, col=2)
    fig_lr.update_yaxes(title_text="Densitas", row=1, col=2)
    st.plotly_chart(fig_lr, use_container_width=True)

    # Grafik 5 (Selaras dengan Notebook Sel 19)
    osm, osr = stats.probplot(log_ret, dist="norm", fit=False)
    slope, intercept, _ = stats.probplot(log_ret, dist="norm")[1]
    lags = np.arange(1, len(diag["acf_r2"]) + 1)

    fig_diag = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.11,
        subplot_titles=("QQ-Plot vs Distribusi Normal", "Autokorelasi Kuadrat Return (ACF r^2)"),
    )
    fig_diag.add_trace(
        go.Scatter(x=osm, y=osr, mode="markers", name="Kuantil Data", marker=dict(size=4, color="#4ade80", opacity=0.75)),
        row=1,
        col=1,
    )
    fig_diag.add_trace(
        go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Garis Normal", line=dict(color="#f43f5e", width=2)),
        row=1,
        col=1,
    )
    fig_diag.add_trace(
        go.Bar(x=lags, y=diag["acf_r2"], name="ACF r^2", marker_color="#a78bfa"),
        row=1,
        col=2,
    )
    fig_diag.add_hline(y=diag["conf_bound"], line_dash="dash", line_color="#f43f5e", row=1, col=2)
    fig_diag.add_hline(y=-diag["conf_bound"], line_dash="dash", line_color="#f43f5e", row=1, col=2)
    fig_diag.update_layout(
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        margin=dict(t=90, b=50, l=55, r=25),
    )
    fig_diag.update_annotations(font_size=13)
    fig_diag.update_xaxes(title_text="Kuantil Teoritis Normal", row=1, col=1)
    fig_diag.update_yaxes(title_text="Kuantil Log Return", row=1, col=1)
    fig_diag.update_xaxes(title_text="Lag (hari)", row=1, col=2)
    fig_diag.update_yaxes(title_text="ACF", row=1, col=2)
    st.plotly_chart(fig_diag, use_container_width=True)

    r_test = test["Log_Return"].dropna()
    comp_df = pd.DataFrame([
        {"Bagian Data": f"Data Latih ({train_pct}%)", "Jumlah Return": params["n_train_returns"], "Rata-rata Log Return": round(params["r_bar"], 6), "Std Harian": round(params["sigma_hat"], 6)},
        {"Bagian Data": f"Data Uji ({100 - train_pct}%)", "Jumlah Return": int(len(r_test)), "Rata-rata Log Return": round(float(r_test.mean()), 6), "Std Harian": round(float(r_test.std(ddof=1)), 6)},
    ])
    st.markdown("**Perbandingan Statistik Log Return Data Latih vs Data Uji** *(data uji hanya untuk diagnosis pasca-simulasi)*")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("**Uji Sensitivitas terhadap Variasi Seed (Seed 1–100)**")
    if st.button("Jalankan Uji Sensitivitas 100 Seed"):
        with st.spinner("Menghitung 100 simulasi dengan variasi seed 1..100..."):
            sens = evaluate_seed_sensitivity(
                params["S0"], params["mu_hat"], params["sigma_hat"], summary["actual"], n_sim=int(n_sim)
            )
        st.success(
            f"MAPE 20 hari pertama (100 seed): min **{sens['mape_20_min']:.2f}%** | rata-rata **{sens['mape_20_mean']:.2f}%** | maks **{sens['mape_20_max']:.2f}%**\n\n"
            f"MAPE seluruh periode uji (100 seed): min **{sens['mape_all_min']:.2f}%** | rata-rata **{sens['mape_all_mean']:.2f}%** | maks **{sens['mape_all_max']:.2f}%**"
        )

with tab4:
    st.subheader("Panduan Penggunaan, Penjelasan Istilah & Keterbatasan Model")

    st.markdown(
        """
        ### Ringkasan Istilah Utama
        - **Simulasi Monte Carlo**: metode simulasi yang membuat ribuan skenario pergerakan harga secara acak untuk melihat rentang kemungkinan harga di masa depan, bukan hanya menghasilkan satu angka perkiraan.
        - **Drift ($\\hat{\\mu}$)**: kecenderungan arah kenaikan atau penurunan rata-rata harga saham berdasarkan data historis pada periode latih.
        - **Volatilitas ($\\hat{\\sigma}$)**: ukuran besarnya gejolak atau fluktuasi harga saham dari hari ke hari; semakin tinggi nilainya, semakin lebar rentang perkiraan harganya.
        - **Interval Prediksi 95%**: rentang batas bawah hingga batas atas (area kuning pada grafik) yang memuat sekitar 95% dari seluruh skenario simulasi pada setiap hari perdagangan.
        - **MAPE (*Mean Absolute Percentage Error*)**: rata-rata persentase selisih antara nilai perkiraan tengah simulasi dan harga aktual yang terjadi (*semakin kecil nilainya, semakin akurat perkiraannya*).
        - **Pembanding Naif**: model acuan sederhana yang menganggap harga saham selalu tetap sama dengan harga awal ($S_0$) sepanjang periode uji.

        ### Ketentuan Penggunaan Dataset Saham Lain
        - **Rentang waktu minimal**: minimal **250 hari perdagangan** (sekitar 1 tahun), disarankan **≥ 3 tahun (~750 hari)** agar estimasi parameter representatif.
        - **Format berkas CSV**: wajib memuat kolom **`Date`** dan **`Adj Close`** (atau minimal **`Close`**). Sistem otomatis mengurutkan data secara kronologis dan membersihkan tanggal duplikat atau nilai tidak valid.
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

    st.markdown("### Perbandingan Ekstensi Non-Parametrik (*Historical Bootstrap*) & Estimasi VaR 95%")
    ext_df = pd.DataFrame([
        {"Metode": "GBM Standar (Asumsi Normal)", "MAE": round(bench["mae_all"], 4), "RMSE": round(bench["rmse_all"], 4), "MAPE (%)": round(bench["mape_all"], 4), "Cakupan PI 95% (%)": round(summary["coverage_95"], 2)},
        {"Metode": "Historical Bootstrap (Resampling Empiris)", "MAE": round(b_mae, 4), "RMSE": round(b_rmse, 4), "MAPE (%)": round(b_mape, 4), "Cakupan PI 95% (%)": round(b_cov, 2)},
    ])
    st.dataframe(ext_df, use_container_width=True, hide_index=True)
    st.info(
        f"**Value at Risk (VaR 95% harian data latih):** `{abs(var_95_daily):.2f}%` "
        f"(pada 5% hari terburuk secara historis, penurunan harian melampaui {abs(var_95_daily):.2f}%)."
    )

    st.warning(
        "**Batasan Model:** GBM mengasumsikan *drift* dan volatilitas konstan sepanjang periode simulasi. "
        "Aplikasi ini disusun untuk tujuan akademik, pemetaan skenario ketidakpastian, dan analisis risiko — **bukan rekomendasi investasi**."
    )
