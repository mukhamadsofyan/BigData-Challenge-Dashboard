# 🛒 Online Retail Intelligence Dashboard
### XGBoost Forecasting + K-Means Clustering

---

## 📁 Struktur File

```
retail_dashboard/
├── app.py              ← Streamlit dashboard utama
├── requirements.txt    ← Library yang dibutuhkan
└── README.md           ← Panduan ini
```

---

## 🚀 Cara 1: Jalankan di Google Colab

Buka Google Colab baru, lalu jalankan cell-cell berikut:

### Cell 1 — Install dependencies
```python
!pip install streamlit ucimlrepo xgboost scikit-learn plotly pyngrok -q
```

### Cell 2 — Upload file app.py
```python
from google.colab import files
uploaded = files.upload()   # upload app.py dari komputer kamu
```

### Cell 3 — Jalankan Streamlit via ngrok
```python
from pyngrok import ngrok
import subprocess, time

# Jalankan streamlit di background
proc = subprocess.Popen(
    ["streamlit", "run", "app.py",
     "--server.port=8501",
     "--server.headless=true",
     "--server.enableCORS=false"],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE
)
time.sleep(5)

# Buka tunnel publik
public_url = ngrok.connect(8501)
print(f"\n✅ Dashboard bisa diakses di:\n{public_url}")
```

> **Catatan**: Daftar akun gratis di https://ngrok.com, lalu jalankan:
> `ngrok.set_auth_token("TOKEN_KAMU")` sebelum `ngrok.connect()`

---

## 💻 Cara 2: Jalankan di Lokal (Laptop/PC)

```bash
# 1. Clone / copy folder ini
cd retail_dashboard

# 2. Install dependencies
pip install -r requirements.txt

# 3. Jalankan
streamlit run app.py
```

Browser akan otomatis terbuka di `http://localhost:8501`

---

## 📊 Fitur Dashboard

### Tab 1 — Overview
- KPI cards: Total Revenue, Pelanggan Unik, Total Order, Avg Order Value
- Grafik revenue bulanan + forecast overlay
- Top 10 negara berdasarkan revenue
- Pola transaksi per hari & per jam

### Tab 2 — Clustering (K-Means)
- Metrik: Silhouette, Davies-Bouldin, Calinski-Harabasz
- PCA 2D scatter plot segmentasi pelanggan
- Donut chart revenue share per cluster
- Bar chart profil RFM per cluster
- Tabel detail cluster

### Tab 3 — Forecasting (XGBoost)
- Metrik akurasi: Train R², Test R², RMSE, MAE, MAPE
- Grafik Actual vs Predicted + Forecast 3 bulan
- Feature importance chart
- Kartu prediksi bulan per bulan

### Tab 4 — Model Report
- Tabel parameter model lengkap
- Diagram alur metodologi pipeline
- Sample data mentah

---

## ⚙️ Konfigurasi Model (Sidebar)

Semua parameter bisa diubah langsung dari sidebar:

| Parameter | Default | Range |
|-----------|---------|-------|
| K (cluster) | 4 | 2–8 |
| n_estimators | 600 | 100–1000 |
| learning_rate | 0.04 | 0.01–0.1 |
| max_depth | 4 | 2–8 |
| Forecast horizon | 3 bulan | 1–6 |

Perubahan langsung diproses ulang secara real-time.

---

## 📈 Hasil yang Diharapkan

**K-Means (K=4):**
- Silhouette Score: ~0.35–0.55
- Segmen: Champions, Loyal, Potentials, At Risk

**XGBoost:**
- Test R²: ~0.75–0.92
- Test MAPE: ~5–15%

---

## 📚 Dataset

- **Sumber**: UCI Machine Learning Repository
- **ID**: 352 — Online Retail
- **Periode**: Desember 2010 – November 2011
- **Ukuran**: 541.909 transaksi
- **Load otomatis** via `ucimlrepo` (perlu koneksi internet)
