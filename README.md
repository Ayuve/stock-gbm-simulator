# Stock Price & Risk Simulator (GBM + Monte Carlo)

Aplikasi simulasi dan analisis risiko pergerakan harga saham menggunakan **Geometric Brownian Motion (GBM)** dan **Simulasi Monte Carlo**, dengan studi kasus utama pada saham **The Coca-Cola Company (`NYSE: KO`, 2019–2026)** serta dukungan analisis untuk saham lain melalui **Yahoo Finance** maupun **Upload CSV**.

> Tersedia dalam dua mode deploy:
> - **Live Web (Vercel):** [https://stock-gbm-simulator.vercel.app/](https://stock-gbm-simulator.vercel.app/) *(aktif instan 24/7, berbasis `public/` + `api/yahoo.mjs` + Plotly.js)*
> - **Streamlit (`app.py`):** `https://stock-gbm-simulator-z7plyxgkncj3doy6jpwjjf.streamlit.app/`

### Tampilan Aplikasi Web (Streamlit)
![Tampilan Live Streamlit — Simulasi Monte Carlo GBM](assets/ui_streamlit_simulasi.png)

---

## Fitur Utama
- **Studi Kasus Benchmark (`KO`) Siap Pakai**: dataset harian `KO` (`2019-12-02` s.d. `2026-11-30`, 1.758 observasi) tersedia langsung di `data/KO_2019_2026_daily.csv` dan `public/data/KO_2019_2026_daily.csv`.
- **Dukungan Multi-Saham**: ambil data langsung lewat kode ticker (`AAPL`, `MSFT`, `BBCA.JK`, `TLKM.JK`, dll.) via endpoint `/api/yahoo` (atau `yfinance` di Streamlit) maupun unggah file `.csv` sendiri dengan penjaga kualitas data otomatis.
- **Diagnostik Asumsi GBM**: uji normalitas *Jarque-Bera* & *Anderson-Darling* / *Shapiro-Wilk*, *skewness*, *excess kurtosis*, QQ-plot, dan autokorelasi $r_t$ serta $r_t^2$ (*volatility clustering*).
- **Evaluasi Terukur**: perbandingan **Median Simulasi GBM vs Pembanding Naif (`S0`)** (*MAE, RMSE, MAPE*), cakupan *Prediction Interval* 95%, evaluasi per sub-periode, dan uji sensitivitas 100 *seed*.
- **Ekstensi Non-Parametrik**: perbandingan tambahan **GBM Standar vs Historical Bootstrap** serta estimasi harian **Value at Risk (VaR 95%)**.

---

## Studi Kasus Utama: Coca-Cola (`KO`, 2019–2026)

| Tahap / Metrik | Hasil |
| :--- | :--- |
| **Dataset** | `KO_2019_2026_daily.csv` (1.758 observasi, tanpa missing & duplikat) |
| **Pembagian Kronologis (80% / 20%)** | Latih: 1.406 hari (`2019-12-02` s.d. `2025-07-08`) · Uji: 352 hari (`2025-07-09` s.d. `2026-11-30`) |
| **Parameter Data Latih** | $\bar{r} = 0.00031107$ · $\hat{\sigma} = 0.01301706$ · $\hat{\mu} = 0.00039579$ · $S_0 = 67.53$ USD |
| **Uji Normalitas ($r_t$)** | Jarque-Bera $= 4793.44$ ($p < 0.001$) · Shapiro-Wilk $= 0.9109$ ($p < 0.001$) · Excess kurtosis $= 8.0263$ |
| **Evaluasi 20 Hari Pertama** | GBM: MAE `$1.0954`, RMSE `$1.2647`, MAPE `1.65%` · Naif: MAPE `1.43%` |
| **Evaluasi Seluruh Uji (352 Hari)** | GBM: MAE `$6.8796`, RMSE `$9.1874`, MAPE `8.26%` · Naif: MAPE `11.71%` |
| **Cakupan PI 95% & Sensitivitas Seed** | Cakupan `100.00%` ($\hat{\sigma}_{\text{latih}} > \sigma_{\text{uji}}$) · 100 seed MAPE seluruh uji: `7.43%–8.70%` |

### Visualisasi Hasil Eksperimen (`KO`)
| Simulasi Monte Carlo & Distribusi Akhir | Perbandingan Aktual & Error Harian (APE %) |
| :---: | :---: |
| ![Simulasi Monte Carlo KO](assets/grafik_3_monte_carlo.png) | ![Perbandingan Aktual vs Simulasi KO](assets/grafik_4_perbandingan_aktual.png) |

| Diagnostik Normalitas & ACF $r_t^2$ | Horizon Pendek: 20 Hari Pertama |
| :---: | :---: |
| ![Diagnostik Asumsi GBM](assets/grafik_5_diagnostik.png) | ![Evaluasi 20 Hari Pertama](assets/grafik_6_horizon_20_hari.png) |

---

## Tata Cara Penggunaan

### 1. Memilih Sumber Data (di Sidebar Aplikasi)
1. **Studi Kasus Acuan: Coca-Cola (`KO`, 2019–2026)**: langsung memuat eksperimen Coca-Cola tanpa koneksi internet.
2. **Ambil Data Online (Yahoo Finance)**: pilih saham acuan (`AAPL`, `MSFT`, `BBCA.JK`, `TLKM.JK`) atau masukkan kode ticker beserta rentang tanggal.
3. **Unggah Berkas CSV Sendiri**: unggah data historis saham berformat `.csv` (pengaturan lanjutan seperti proporsi data latih, jumlah lintasan, dan *seed* tersedia pada menu expander).

### 2. Syarat & Catatan Dataset
- **Kolom wajib CSV**: `Date` dan `Adj Close` (jika `Adj Close` tidak ada, sistem otomatis memakai `Close` dengan notifikasi).
- **Rentang waktu minimal**: minimal **250 hari perdagangan** ($\approx 1$ tahun) agar estimasi parameter dapat dijalankan, dan **disarankan $\ge 3$ tahun ($\approx 750$ hari)** agar drift & volatilitas lebih stabil.
- **Data uji minimal**: panjang *test split* harus minimal **20 hari perdagangan**.
- **Urutan waktu**: data selalu dibagi secara kronologis (tidak diacak) untuk mencegah *data leakage*.

### 3. Membaca Hasil
1. **Ringkasan Hasil & 5 Kartu KPI**: menampilkan estimasi drift tahunan, volatilitas tahunan, cakupan interval prediksi 95%, serta MAPE keseluruhan.
2. **Tab 1 — Simulasi & Evaluasi Prediksi**: grafik lintasan Monte Carlo & distribusi harga akhir (*Grafik 3*), perbandingan aktual vs simulasi beserta APE harian (*Grafik 4*), tabel evaluasi **GBM vs Pembanding Naif** & per sub-periode, serta fokus 20 hari pertama (*Grafik 6*).
3. **Tab 2 — Eksplorasi Data & Harga Historis**: grafik *Candlestick* OHLC + `Adj Close`, volume perdagangan, dan *log return* harian dengan pemilih rentang (`6B`, `1T`, `3T`, `Semua`), serta statistik deskriptif.
4. **Tab 3 — Diagnostik Asumsi Model**: grafik *log return* & distribusi terhadap kurva normal (*Grafik 2*), QQ-Plot & ACF $r_t^2$ (*Grafik 5*), uji Jarque-Bera & Anderson-Darling / Shapiro-Wilk, serta uji sensitivitas 100 *seed*.
5. **Tab 4 — Panduan, Ekstensi & Keterbatasan**: ringkasan istilah, perbandingan *Historical Bootstrap* vs GBM standar, dan estimasi **VaR 95%** harian.

---

## Struktur Proyek

```text
stock-gbm-simulator/
├── api/
│   └── yahoo.mjs                            # Serverless endpoint Yahoo Finance untuk Vercel
├── public/
│   ├── index.html                           # Aplikasi web statis (Plotly.js + dark mode)
│   ├── styles.css                           # Styling responsif aplikasi Vercel
│   ├── app.js                               # Controller UI & grafik interaktif
│   ├── gbm-engine.js                        # Modul math GBM, Monte Carlo, CSV parser & diagnostik
│   └── data/
│       └── KO_2019_2026_daily.csv           # Salinan dataset default untuk Vercel static hosting
├── vercel.json                              # Konfigurasi outputDirectory Vercel ("public")
├── .streamlit/
│   └── config.toml                          # Konfigurasi tema gelap Streamlit
├── app.py                                   # Aplikasi web interaktif (Streamlit + Plotly)
├── src/
│   ├── __init__.py
│   ├── data_loader.py                       # Loader KO default, yfinance, & validasi CSV
│   ├── gbm.py                               # Estimasi parameter GBM, Monte Carlo & Bootstrap
│   └── diagnostics.py                       # Uji normalitas, ACF, metrik & sensitivitas seed
├── data/
│   └── KO_2019_2026_daily.csv               # Dataset historis The Coca-Cola Company (2019–2026)
├── assets/                                  # Grafik hasil eksperimen KO untuk dokumentasi
├── Tugas_Besar_PSO_GBM_MonteCarlo_KO.ipynb  # Notebook lengkap (termasuk Plotly & ipywidgets)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Deploy ke Vercel & Menjalankan Secara Lokal

### Deploy ke Vercel (Direkomendasikan agar aktif 24/7)
1. Buka [vercel.com/new](https://vercel.com/new) dan login menggunakan GitHub.
2. Pilih **Import** pada repositori `Ayuve/stock-gbm-simulator`.
3. Biarkan **Framework Preset = Other** (konfigurasi `vercel.json` dan `api/yahoo.mjs` terbaca otomatis), lalu klik **Deploy**.

### Menjalankan Versi Streamlit Secara Lokal
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## Keterbatasan
- GBM standar mengasumsikan *drift* ($\mu$) dan volatilitas ($\sigma$) konstan sepanjang waktu serta *log return* berdistribusi normal, padahal data pasar nyata sering memiliki *fat tails* dan *volatility clustering*.
- Aplikasi ini ditujukan untuk **pembelajaran pemodelan stokastik, simulasi risiko, dan eksplorasi skenario**, **bukan rekomendasi investasi**.
