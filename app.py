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
    page_title="Simulator Risiko & Harga Saham (Monte Carlo)",
    page_icon="📈",
    layout="wide",
)


def fmt_price(val: float, currency_prefix: str) -> str:
    """Format price nicely according to USD ($) or IDR (Rp) convention."""
    if currency_prefix == "Rp":
        return f"Rp{val:,.0f}"
    return f"{currency_prefix}{val:,.2f}"


st.title("📈 Simulator Prediksi & Risiko Harga Saham")
st.caption(
    "Alat bantu visual untuk melihat **seberapa lebar kemungkinan naik-turunnya harga saham** di masa depan. "
    "Contoh bawaan: **Coca-Cola (`KO`)** — atau coba saham lain dari **Yahoo Finance** maupun **file CSV** milikmu."
)

with st.expander("🧭 Baru pertama kali mencoba? Baca 3 langkah cepat ini", expanded=False):
    st.markdown(
        """
        1. **Pilih saham di menu sebelah kiri**:
           - Mau langsung lihat contoh? Biarkan pilihan **`Contoh Bawaan: Coca-Cola (KO)`**.
           - Mau coba saham lain? Pilih **`Cari Saham Lain (Online)`** lalu pilih saham populer atau ketik kodenya (misal `AAPL` untuk Apple, `BBCA.JK` untuk Bank BCA).
           - Punya data sendiri? Pilih **`Upload File CSV`**.
        2. **Tidak perlu bingung soal angka parameter**: pengaturan teknis (porsi data belajar, jumlah simulasi, dan *seed*) sudah diatur otomatis ke nilai standar terbaik.
        3. **Cara membaca hasil**: langsung lihat **Kotak Ringkasan** dan **Tab 1 (Hasil Prediksi & Risiko)** — garis **hitam** adalah harga asli, area **kuning** adalah perkiraan rentang kemungkinan harga.
        """
    )

# ================= SIDEBAR RAMAH PENGGUNA =================
st.sidebar.header("1. Pilih Saham yang Ingin Dicek")

source_mode = st.sidebar.radio(
    "Sumber Data",
    [
        "Contoh Bawaan: Coca-Cola (KO)",
        "Cari Saham Lain (Online)",
        "Upload File CSV Sendiri",
    ],
    help="Jika bingung harus mulai dari mana, gunakan Contoh Bawaan Coca-Cola (KO).",
)

raw_df = None
source_label = "Coca-Cola (KO) · 2019–2026"
currency_prefix = "$"

if source_mode == "Contoh Bawaan: Coca-Cola (KO)":
    try:
        raw_df = load_ko_default()
        st.sidebar.success("Dataset Coca-Cola (`KO`) siap dipakai tanpa internet.")
    except Exception as exc:
        st.error(f"Gagal memuat dataset default KO: {exc}")
        st.stop()

elif source_mode == "Cari Saham Lain (Online)":
    preset_map = {
        "Apple (AAPL)": "AAPL",
        "Microsoft (MSFT)": "MSFT",
        "Bank BCA (BBCA.JK)": "BBCA.JK",
        "Telkom Indonesia (TLKM.JK)": "TLKM.JK",
        "Ketik Kode Sendiri...": "",
    }
    preset_choice = st.sidebar.selectbox("Pilih Saham Populer atau Ketik Sendiri", list(preset_map.keys()))
    if preset_choice == "Ketik Kode Sendiri...":
        ticker_input = st.sidebar.text_input(
            "Kode Saham (Ticker)",
            value="BBRI.JK",
            help="Saham AS: KO, AAPL, NVDA. Saham Indonesia pakai akhiran .JK, misal BBCA.JK, TLKM.JK.",
        )
    else:
        ticker_input = preset_map[preset_choice]

    c_d1, c_d2 = st.sidebar.columns(2)
    start_dt = c_d1.date_input("Dari Tanggal", value=date(2020, 1, 1))
    end_dt = c_d2.date_input("Sampai Tanggal", value=date.today())
    st.sidebar.caption("Saran rentang waktu: minimal 1 tahun, paling ideal 3–5 tahun ke belakang.")

    if start_dt >= end_dt:
        st.error("Tanggal awal harus lebih kecil dari tanggal akhir.")
        st.stop()
    if (end_dt - start_dt).days < 365:
        st.warning("Rentang tanggal kurang dari 1 tahun; data bursa mungkin belum cukup untuk diuji (minimal 250 hari bursa).")

    if ticker_input.strip().upper().endswith(".JK"):
        currency_prefix = "Rp"

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_fetch(tkr: str, s: str, e: str) -> pd.DataFrame:
        return fetch_yahoo_stock(tkr, s, e)

    with st.spinner(f"Mengambil data saham {ticker_input.upper()}..."):
        try:
            raw_df = _cached_fetch(ticker_input, str(start_dt), str(end_dt + timedelta(days=1)))
            source_label = f"{ticker_input.strip().upper()} ({start_dt} s.d. {end_dt})"
        except Exception as exc:
            st.error(f"Gagal mengambil data saham '{ticker_input}': {exc}")
            st.info("Pastikan kode ticker benar dan koneksi internet aktif, atau kembali ke Contoh Bawaan Coca-Cola (KO).")
            st.stop()

else:
    uploaded = st.sidebar.file_uploader("Unggah File CSV Harga Saham", type=["csv"])
    st.sidebar.caption(
        "File CSV minimal harus punya kolom **`Date`** (tanggal) dan **`Adj Close`** atau **`Close`** (harga penutupan), "
        "minimal 250 baris (~1 tahun data harian)."
    )
    if uploaded is None:
        st.info(
            "Silakan unggah file CSV pada panel sebelah kiri, atau pilih **Contoh Bawaan: Coca-Cola (KO)** untuk langsung melihat demo."
        )
        st.stop()
    try:
        raw_df = pd.read_csv(uploaded)
        source_label = f"File CSV: {uploaded.name}"
        if st.sidebar.checkbox("Harga dalam Rupiah (Rp)", value=False):
            currency_prefix = "Rp"
    except Exception as exc:
        st.error(f"File CSV gagal dibaca: {exc}")
        st.stop()

st.sidebar.divider()
st.sidebar.header("2. Pengaturan Simulasi")
with st.sidebar.expander("🔧 Pengaturan Lanjutan (Opsional — boleh dibiarkan)", expanded=False):
    train_pct = st.slider(
        "Porsi Data Belajar Model (%)",
        min_value=60,
        max_value=90,
        value=80,
        step=5,
        help="Berapa persen data lama dipakai model untuk belajar pola, sisanya dipakai menguji akurasi.",
    )
    n_sim = st.slider(
        "Jumlah Skenario Simulasi",
        min_value=200,
        max_value=5000,
        value=1000,
        step=200,
        help="Semakin banyak skenario acak (default 1.000), rentang kemungkinan semakin halus dan stabil.",
    )
    seed_val = st.number_input(
        "Angka Pengacak (Seed)",
        min_value=0,
        max_value=99999,
        value=42,
        step=1,
        help="Biarkan tetap (42) agar hasil simulasi konsisten setiap kali dibuka ulang.",
    )
    sample_show = st.slider(
        "Garis Tipis yang Ditampilkan di Grafik",
        min_value=20,
        max_value=200,
        value=60,
        step=20,
        help="Mengatur seberapa banyak lintasan skenario tipis yang digambar agar grafik tetap ringan.",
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
    st.error(f"Data belum memenuhi syarat simulasi: {exc}")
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

# Ringkasan Bahasa Sehari-hari untuk Orang Awam
actual_end = float(summary["actual"][-1])
pred_low_end = float(summary["ci_low"][-1])
pred_high_end = float(summary["ci_high"][-1])
in_band_txt = "berada di dalam" if pred_low_end <= actual_end <= pred_high_end else "keluar dari"
naive_all_mape = float(bench["eval_table"].iloc[3]["MAPE (%)"])
better_txt = (
    f"lebih akurat dibanding menebak harga diam saja ({naive_all_mape:.2f}%)"
    if bench["mape_all"] < naive_all_mape
    else f"sedikit kalah dari tebakan harga diam saja ({naive_all_mape:.2f}%) karena arah tren berubah"
)

st.info(
    f"**Ringkasan Cepat ({source_label}):** Dari data **{meta['n_train']:,} hari belajar**, model membaca kecenderungan tren "
    f"**{params['mu_annual_pct']:+.2f}% per tahun** dengan tingkat naik-turun (risiko) **{params['sigma_annual_pct']:.2f}% per tahun**. "
    f"Saat diuji pada **{meta['n_test']:,} hari berikutnya** mulai dari harga **{fmt_price(params['S0'], currency_prefix)}**, "
    f"harga asli di hari terakhir (**{fmt_price(actual_end, currency_prefix)}**) **{in_band_txt}** rentang perkiraan 95% "
    f"(**{fmt_price(pred_low_end, currency_prefix)} – {fmt_price(pred_high_end, currency_prefix)}**), dengan rata-rata selisih prediksi "
    f"**{bench['mape_all']:.2f}%** ({better_txt})."
)

# 5 KPI Utama dengan Bahasa Mudah Dipahami
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    "Lama Data Saham",
    f"{meta['n_obs']:,} hari",
    f"{meta['n_train']} belajar · {meta['n_test']} uji",
    help="Jumlah hari perdagangan saham yang dianalisis. Sebagian dipakai belajar, sisanya dipakai menguji.",
)
k2.metric(
    "Harga Awal Uji",
    fmt_price(params["S0"], currency_prefix),
    f"Tanggal: {str(train['Date'].iloc[-1].date())}",
    help="Harga saham di akhir masa belajar yang dijadikan titik awal simulasi.",
)
k3.metric(
    "Arah Tren / Tahun",
    f"{params['mu_annual_pct']:+.2f}%",
    f"~{params['mu_hat']*100:.4f}% / hari",
    help="Rata-rata laju kenaikan atau penurunan harga per tahun dari data belajar (drift).",
)
k4.metric(
    "Tingkat Risiko / Tahun",
    f"{params['sigma_annual_pct']:.2f}%",
    f"~{params['sigma_hat']*100:.2f}% / hari",
    help="Seberapa liar harga berfluktuasi (volatilitas). Makin besar angkanya, rentang prediksi makin lebar.",
)
k5.metric(
    "Rata-rata Selisih Prediksi",
    f"{bench['mape_all']:.2f}%",
    f"20 hari awal: {bench['mape_20']:.2f}%",
    help="MAPE: rata-rata selisih persentase antara tebakan tengah simulasi dan harga asli. Makin kecil makin dekat.",
)

# ================= TABS (URUT DARI PALING MUDAH KE TEKNIS) =================
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 1. Hasil Prediksi & Risiko",
    "📈 2. Riwayat Harga Saham",
    "🔬 3. Uji Kelayakan Model (Analis)",
    "📖 4. Kamus Istilah & Panduan",
])

with tab1:
    st.subheader(f"Simulasi {n_sim:,} Kemungkinan Pergerakan Harga ({h_full} Hari ke Depan)")
    st.markdown(
        "**Cara membaca grafik:** Bayangkan komputer melempar ribuan skenario pergerakan saham. "
        "**Area kuning** adalah zona 95% kemungkinan harga berada, **garis merah putus-putus** adalah nilai tengah skenario, "
        "dan **garis hitam** adalah harga asli yang benar-benar terjadi."
    )

    dates_str = pd.to_datetime(summary["dates_test"]).strftime("%Y-%m-%d").tolist()
    fig_mc = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.68, 0.32],
        subplot_titles=(f"Skenario Simulasi vs Harga Asli", f"Sebaran Harga di Hari Terakhir (Ke-{h_full})"),
    )
    fig_mc.add_trace(
        go.Scatter(
            x=dates_str + dates_str[::-1],
            y=list(summary["ci_high"]) + list(summary["ci_low"])[::-1],
            fill="toself",
            fillcolor="rgba(250, 204, 21, 0.25)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Rentang Kemungkinan 95%",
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
                line=dict(color="steelblue", width=0.8),
                opacity=0.22,
                name="Contoh Skenario Acak" if j == 0 else None,
                legendgroup="sampel",
                showlegend=(j == 0),
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["sim_mean"], mode="lines", name="Rata-rata Simulasi", line=dict(color="#ea580c", width=2)), row=1, col=1)
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["sim_median"], mode="lines", name="Nilai Tengah (Median)", line=dict(color="#dc2626", width=2.2, dash="dash")), row=1, col=1)
    fig_mc.add_trace(go.Scatter(x=dates_str, y=summary["actual"], mode="lines", name="Harga Asli (Aktual)", line=dict(color="#0f172a", width=2.4)), row=1, col=1)

    fig_mc.add_trace(
        go.Histogram(y=summary["sim_prices"][-1, :], nbinsy=35, name="Sebaran Harga Akhir", marker_color="rgba(70,130,180,0.7)", showlegend=False),
        row=1,
        col=2,
    )
    fig_mc.add_hline(y=float(summary["sim_mean"][-1]), line_color="#ea580c", line_width=2, row=1, col=2)
    fig_mc.add_hline(y=float(summary["sim_median"][-1]), line_color="#dc2626", line_dash="dash", line_width=2, row=1, col=2)
    fig_mc.add_hline(
        y=actual_end,
        line_color="#0f172a",
        line_width=2.2,
        annotation_text=f"Asli: {fmt_price(actual_end, currency_prefix)}",
        row=1,
        col=2,
    )
    fig_mc.update_layout(height=470, template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig_mc, use_container_width=True)

    c_s1, c_s2, c_s3, c_s4 = st.columns(4)
    c_s1.metric("Tebakan Tengah Akhir", fmt_price(float(summary["sim_median"][-1]), currency_prefix), f"Rata-rata: {fmt_price(float(summary['sim_mean'][-1]), currency_prefix)}")
    c_s2.metric("Harga Asli Akhir", fmt_price(actual_end, currency_prefix), f"Di persentil ke-{summary['final_percentile']:.1f}")
    c_s3.metric("Hari Asli Masuk Zona Kuning", f"{summary['coverage_95']:.1f}%", f"20 hari awal: {summary['coverage_20']:.1f}%")
    c_s4.metric("Rentang Akhir 95%", f"{fmt_price(pred_low_end, currency_prefix)} – {fmt_price(pred_high_end, currency_prefix)}")

    c_ev1, c_ev2 = st.columns(2)
    with c_ev1:
        st.markdown("**Seberapa Akurat vs Tebakan Paling Sederhana?** *(Nilai lebih kecil = lebih baik)*")
        st.dataframe(bench["eval_table"], use_container_width=True)
    with c_ev2:
        st.markdown("**Akurasi Simulasi di Awal vs Akhir Periode Uji**")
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
            name="Rentang Kemungkinan 95%",
        )
    )
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["sim_mean"][:k20], mode="lines", name="Rata-rata Simulasi", line=dict(color="#ea580c", width=2)))
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["sim_median"][:k20], mode="lines", name="Nilai Tengah (Median)", line=dict(color="#dc2626", width=2, dash="dash")))
    fig_20.add_trace(go.Scatter(x=dates_str[:k20], y=summary["actual"][:k20], mode="lines+markers", name="Harga Asli", line=dict(color="#0f172a", width=2.4)))
    fig_20.update_layout(title=f"Tampilan Dekat: {k20} Hari Perdagangan Pertama", height=360, template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig_20, use_container_width=True)

with tab2:
    st.subheader(f"Riwayat Pergerakan Harga — {meta['source']}")
    first_p = float(df["Adj Close"].iloc[0])
    last_p = float(df["Adj Close"].iloc[-1])
    total_chg_pct = ((last_p - first_p) / first_p) * 100.0
    st.write(
        f"Selama periode **{meta['start_date']}** hingga **{meta['end_date']}** (**{meta['n_obs']:,}** hari bursa), "
        f"harga saham bergerak dari **{fmt_price(first_p, currency_prefix)}** menjadi **{fmt_price(last_p, currency_prefix)}** "
        f"(perubahan kumulatif **{total_chg_pct:+.1f}%**). Tidak ada tanggal ganda atau nilai kosong pada data bersih."
    )

    fig_ohlc = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.72, 0.28],
        subplot_titles=("Grafik Harga Harian (Candlestick & Harga Penyesuaian)", "Volume Transaksi Harian"),
    )
    fig_ohlc.add_trace(
        go.Candlestick(x=df["Date"], open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Harga Harian (OHLC)"),
        row=1,
        col=1,
    )
    fig_ohlc.add_trace(
        go.Scatter(x=df["Date"], y=df["Adj Close"], name="Harga Acuan (Adj Close)", line=dict(color="#0f766e", width=1.6)),
        row=1,
        col=1,
    )
    fig_ohlc.add_trace(
        go.Bar(x=df["Date"], y=df["Volume"], name="Volume", marker_color="rgba(90, 127, 192, 0.55)"),
        row=2,
        col=1,
    )
    fig_ohlc.update_layout(height=520, template="plotly_white", hovermode="x unified", xaxis_rangeslider_visible=False)
    st.plotly_chart(fig_ohlc, use_container_width=True)

    with st.expander("Lihat Tabel Data Mentah & Statistik Lengkap"):
        c_t1, c_t2 = st.columns(2)
        with c_t1:
            st.markdown("**5 Data Awal & 5 Data Akhir**")
            st.dataframe(pd.concat([df.head(5), df.tail(5)]), use_container_width=True)
        with c_t2:
            st.markdown("**Statistik Deskriptif**")
            st.dataframe(df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].describe().round(4), use_container_width=True)

with tab3:
    st.subheader("Uji Kelayakan Asumsi Model (Bagian Analis & Akademik)")
    st.markdown(
        "Model *Geometric Brownian Motion (GBM)* mengasumsikan dua hal: **(1) perubahan harian mengikuti kurva lonceng normal**, "
        "dan **(2) tingkat gejolak harga stabil dari waktu ke waktu**. Panel ini memeriksa apakah data saham asli memenuhi kedua syarat tersebut."
    )

    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
    c_m1.metric("Kecondongan (Skewness)", f"{diag['skewness']:.4f}", help="Negatif berarti kejatuhan tajam lebih sering daripada lonjakan ekstrem.")
    c_m2.metric("Ketajaman Ekor (Excess Kurtosis)", f"{diag['excess_kurtosis']:.4f}", help="Nilai > 0 berarti kejadian ekstrem lebih sering muncul dibanding kurva normal.")
    c_m3.metric("Uji Jarque-Bera", f"{diag['jb_stat']:.2f}", f"p = {diag['jb_p']:.3g}")
    c_m4.metric("Uji Shapiro-Wilk", f"{diag['sw_stat']:.4f}", f"p = {diag['sw_p']:.3g}")

    if diag["shapiro_note"]:
        st.info(diag["shapiro_note"])

    if diag["jb_p"] < 0.05:
        st.warning(
            "**Temuan Uji Normalitas:** Data perubahan harian **tidak berdistribusi normal murni** ($p < 0{,}05$). "
            "Artinya, di dunia nyata lonjakan atau kejatuhan tajam masih bisa terjadi lebih sering daripada perkiraan teori GBM."
        )
    else:
        st.success("**Temuan Uji Normalitas:** Perubahan harian cukup mendekati distribusi normal pada taraf 5%.")

    x_norm = np.linspace(log_ret.min(), log_ret.max(), 300)
    pdf_norm = stats.norm.pdf(x_norm, loc=diag["mean"], scale=diag["std"])

    fig_lr = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Persentase Perubahan Harian (Log Return)", "Sebaran Data vs Kurva Normal Ideal"),
        column_widths=[0.6, 0.4],
    )
    fig_lr.add_trace(
        go.Scatter(x=df["Date"].iloc[1:], y=log_ret, mode="lines", name="Log Return", line=dict(color="#16a34a", width=1)),
        row=1,
        col=1,
    )
    fig_lr.add_trace(
        go.Histogram(x=log_ret, nbinsx=50, histnorm="probability density", name="Data Asli", marker_color="rgba(22, 163, 74, 0.55)"),
        row=1,
        col=2,
    )
    fig_lr.add_trace(
        go.Scatter(x=x_norm, y=pdf_norm, mode="lines", name="Kurva Normal Ideal", line=dict(color="#dc2626", width=2.2)),
        row=1,
        col=2,
    )
    fig_lr.update_layout(height=390, template="plotly_white")
    st.plotly_chart(fig_lr, use_container_width=True)

    osm, osr = stats.probplot(log_ret, dist="norm", fit=False)
    slope, intercept, _ = stats.probplot(log_ret, dist="norm")[1]
    lags = np.arange(1, len(diag["acf_r2"]) + 1)

    fig_diag = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("QQ-Plot (Mengecek Ekor Distribusi)", "Pola Gejolak Berkelompok (ACF r^2)"),
    )
    fig_diag.add_trace(
        go.Scatter(x=osm, y=osr, mode="markers", name="Data", marker=dict(size=4, color="#16a34a", opacity=0.7)),
        row=1,
        col=1,
    )
    fig_diag.add_trace(
        go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Garis Normal", line=dict(color="#dc2626", width=2)),
        row=1,
        col=1,
    )
    fig_diag.add_trace(
        go.Bar(x=lags, y=diag["acf_r2"], name="ACF r^2", marker_color="#7c3aed"),
        row=1,
        col=2,
    )
    fig_diag.add_hline(y=diag["conf_bound"], line_dash="dash", line_color="#dc2626", row=1, col=2)
    fig_diag.add_hline(y=-diag["conf_bound"], line_dash="dash", line_color="#dc2626", row=1, col=2)
    fig_diag.update_layout(height=390, template="plotly_white")
    st.plotly_chart(fig_diag, use_container_width=True)

    r_test = test["Log_Return"].dropna()
    comp_df = pd.DataFrame([
        {"Bagian": f"Data Belajar ({train_pct}%)", "Jumlah Hari": params["n_train_returns"], "Rata-rata Return/Hari": round(params["r_bar"], 6), "Gejolak/Hari (Std)": round(params["sigma_hat"], 6)},
        {"Bagian": f"Data Uji ({100 - train_pct}%)", "Jumlah Hari": int(len(r_test)), "Rata-rata Return/Hari": round(float(r_test.mean()), 6), "Gejolak/Hari (Std)": round(float(r_test.std(ddof=1)), 6)},
    ])
    st.markdown("**Perbandingan Kondisi Masa Belajar vs Masa Uji**")
    st.dataframe(comp_df, use_container_width=True)

    st.markdown("**Uji Kestabilan Hasil terhadap 100 Variasi Angka Acak (Seed 1–100)**")
    if st.button("Jalankan Uji 100 Seed"):
        with st.spinner("Menghitung 100 variasi simulasi..."):
            sens = evaluate_seed_sensitivity(
                params["S0"], params["mu_hat"], params["sigma_hat"], summary["actual"], n_sim=int(n_sim)
            )
        st.success(
            f"Selisih prediksi 20 hari pertama (100 seed): **{sens['mape_20_min']:.2f}% – {sens['mape_20_max']:.2f}%** (rata-rata **{sens['mape_20_mean']:.2f}%**)\n\n"
            f"Selisih prediksi seluruh masa uji (100 seed): **{sens['mape_all_min']:.2f}% – {sens['mape_all_max']:.2f}%** (rata-rata **{sens['mape_all_mean']:.2f}%**)"
        )

with tab4:
    st.subheader("Kamus Istilah, Panduan Lengkap & Perbandingan Alternatif")

    st.markdown(
        """
        ### Kamus Istilah Singkat
        - **Monte Carlo**: metode menjalankan ribuan skenario acak sekaligus untuk melihat rentang kemungkinan hasil, bukan hanya satu angka tebakan.
        - **Arah Tren (*Drift*)**: rata-rata laju kenaikan atau penurunan harga saham dari data masa lalu.
        - **Tingkat Risiko (*Volatilitas*)**: ukuran seberapa besar harga berfluktuasi naik-turun setiap hari.
        - **Area Kuning (Interval Prediksi 95%)**: rentang batas bawah hingga batas atas di mana 95 dari 100 skenario simulasi jatuh di dalamnya.
        - **MAPE (Rata-rata Selisih Prediksi)**: persentase seberapa jauh tebakan tengah simulasi meleset dari harga asli (*makin kecil makin akurat*).
        - **Pembanding Naif**: tebakan paling polos, yaitu menganggap harga ke depan diam saja sama persis dengan harga awal. Model simulasi berguna jika kesalahannya lebih kecil daripada tebakan naif ini.

        ### Syarat & Catatan Jika Mengganti Dataset Saham Lain
        - **Rentang waktu minimal**: data minimal **250 hari bursa (~1 tahun)**, disarankan **≥ 3 tahun (~750 hari)** agar karakter risikonya tidak terdistorsi satu musim saja.
        - **Format file CSV**: wajib memuat kolom **`Date`** (tanggal) dan **`Adj Close`** atau **`Close`** (harga). Sistem otomatis mengurutkan tanggal dan membersihkan baris duplikat/kosong.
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

    st.markdown("### Alternatif Metode (*Historical Bootstrap*) & Estimasi Risiko Harian")
    ext_df = pd.DataFrame([
        {"Metode": "GBM Standar (Asumsi Normal)", "MAE": round(bench["mae_all"], 4), "RMSE": round(bench["rmse_all"], 4), "MAPE (%)": round(bench["mape_all"], 4), "Cakupan Zona 95% (%)": round(summary["coverage_95"], 2)},
        {"Metode": "Historical Bootstrap (Sampel Riwayat Asli)", "MAE": round(b_mae, 4), "RMSE": round(b_rmse, 4), "MAPE (%)": round(b_mape, 4), "Cakupan Zona 95% (%)": round(b_cov, 2)},
    ])
    st.dataframe(ext_df, use_container_width=True)
    st.info(
        f"**Risiko Penurunan Ekstrem Harian (VaR 95%):** `{abs(var_95_daily):.2f}%` — artinya dalam 5% hari terburuk secara historis, "
        f"harga saham ini pernah turun lebih dari **{abs(var_95_daily):.2f}%** dalam satu hari."
    )

    st.warning(
        "**Catatan Batasan:** Simulasi ini menggunakan pola statistik masa lalu dengan asumsi tren dan risiko tetap konstan. "
        "Hasilnya ditujukan untuk membaca **peta risiko dan rentang skenario**, **bukan saran atau sinyal jual-beli saham**."
    )
