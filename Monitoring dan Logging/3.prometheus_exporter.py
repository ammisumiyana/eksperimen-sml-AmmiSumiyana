"""
prometheus_exporter.py
======================
Custom Prometheus exporter untuk ML model monitoring.
Mengekspos 10+ metriks untuk Advanced level.

Menjalankan:
    pip install prometheus-client
    python prometheus_exporter.py

Metriks tersedia di: http://localhost:8000/metrics

Author  : Ammii
Program : MSML — Kriteria 4 (Advanced)
"""

import time
import random
import threading
import numpy as np
from prometheus_client import (
    start_http_server,
    Gauge, Counter, Histogram, Summary, Info,
)

# ── Metric Definitions ─────────────────────────────────────────────────────────

# 1. Accuracy metriks model saat inference
MODEL_ACCURACY = Gauge(
    "ml_model_accuracy",
    "Akurasi model pada batch inference terbaru"
)

# 2. Latensi prediksi (histogram)
PREDICTION_LATENCY = Histogram(
    "ml_prediction_latency_seconds",
    "Latensi prediksi model dalam detik",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5, 1.0]
)

# 3. Total request prediksi
PREDICTION_REQUESTS_TOTAL = Counter(
    "ml_prediction_requests_total",
    "Total jumlah request prediksi yang diterima",
    ["status"]        # labels: success / error
)

# 4. F1-Score metriks
MODEL_F1_SCORE = Gauge(
    "ml_model_f1_score",
    "F1-Score model pada evaluasi terbaru"
)

# 5. Precision metriks
MODEL_PRECISION = Gauge(
    "ml_model_precision",
    "Precision model pada evaluasi terbaru"
)

# 6. Recall metriks
MODEL_RECALL = Gauge(
    "ml_model_recall",
    "Recall model pada evaluasi terbaru"
)

# 7. ROC-AUC score
MODEL_ROC_AUC = Gauge(
    "ml_model_roc_auc",
    "ROC-AUC score model"
)

# 8. Prediksi class distribution
PREDICTION_CLASS_DIST = Gauge(
    "ml_prediction_class_distribution",
    "Distribusi prediksi per kelas",
    ["class_label"]   # labels: 0 / 1
)

# 9. Model drift score (data drift detection)
MODEL_DRIFT_SCORE = Gauge(
    "ml_model_drift_score",
    "Skor drift data input terhadap distribusi training (0=no drift, 1=high drift)"
)

# 10. Batch size per inference
INFERENCE_BATCH_SIZE = Gauge(
    "ml_inference_batch_size",
    "Ukuran batch pada inference terbaru"
)

# 11. Memory usage (MB)
MODEL_MEMORY_MB = Gauge(
    "ml_model_memory_mb",
    "Penggunaan memori model dalam MB"
)

# 12. Uptime seconds
SERVICE_UPTIME_SECONDS = Counter(
    "ml_service_uptime_seconds_total",
    "Total waktu layanan berjalan dalam detik"
)

# 13. Error rate
PREDICTION_ERROR_RATE = Gauge(
    "ml_prediction_error_rate",
    "Persentase prediksi yang error dalam 1 menit terakhir"
)

# 14. Model info
MODEL_INFO = Info(
    "ml_model_info",
    "Informasi model yang sedang digunakan"
)


# ── Simulate ML Metrics ────────────────────────────────────────────────────────
def simulate_inference_metrics():
    """
    Simulasi proses inference model dan update metriks.
    Dalam produksi, fungsi ini diganti dengan logika model nyata.
    """
    MODEL_INFO.info({
        "model_name"   : "RandomForestClassifier",
        "version"      : "1.0.0",
        "dataset"      : "heart_disease_uci",
        "python_version": "3.12.7",
        "mlflow_version": "2.19.0",
    })

    print("🚀 Prometheus ML Exporter started on http://localhost:8000/metrics")
    print("📊 Exposing 14 custom metrics for Heart Disease ML model")

    while True:
        # Simulasi batch inference
        batch_size = random.randint(10, 100)
        INFERENCE_BATCH_SIZE.set(batch_size)

        # Simulasi latensi
        for _ in range(batch_size):
            latency = random.uniform(0.002, 0.05)
            with PREDICTION_LATENCY.time():
                time.sleep(latency * 0.01)   # scaled for demo

        # Simulasi metriks performa (sekitar baseline ± noise)
        acc   = np.clip(random.gauss(0.872, 0.015), 0, 1)
        f1    = np.clip(random.gauss(0.870, 0.015), 0, 1)
        prec  = np.clip(random.gauss(0.875, 0.012), 0, 1)
        rec   = np.clip(random.gauss(0.868, 0.018), 0, 1)
        auc   = np.clip(random.gauss(0.930, 0.010), 0, 1)
        drift = np.clip(random.gauss(0.05, 0.02),   0, 1)
        mem   = random.uniform(120, 180)

        MODEL_ACCURACY.set(acc)
        MODEL_F1_SCORE.set(f1)
        MODEL_PRECISION.set(prec)
        MODEL_RECALL.set(rec)
        MODEL_ROC_AUC.set(auc)
        MODEL_DRIFT_SCORE.set(drift)
        MODEL_MEMORY_MB.set(mem)

        # Class distribution
        class_0_pct = random.uniform(0.45, 0.55)
        PREDICTION_CLASS_DIST.labels(class_label="0").set(class_0_pct)
        PREDICTION_CLASS_DIST.labels(class_label="1").set(1 - class_0_pct)

        # Request counters
        success_count = int(batch_size * random.uniform(0.97, 1.0))
        error_count   = batch_size - success_count
        PREDICTION_REQUESTS_TOTAL.labels(status="success").inc(success_count)
        PREDICTION_REQUESTS_TOTAL.labels(status="error").inc(error_count)

        # Error rate
        error_rate = error_count / batch_size if batch_size > 0 else 0
        PREDICTION_ERROR_RATE.set(error_rate)

        # Uptime
        SERVICE_UPTIME_SECONDS.inc(15)

        print(
            f"[Metrics] acc={acc:.4f} | f1={f1:.4f} | "
            f"auc={auc:.4f} | drift={drift:.4f} | batch={batch_size}"
        )
        time.sleep(15)


if __name__ == "__main__":
    # Start Prometheus HTTP server
    start_http_server(8000)
    print("✅ Prometheus exporter running on :8000")

    # Run simulation in background thread
    thread = threading.Thread(target=simulate_inference_metrics, daemon=True)
    thread.start()

    # Keep main thread alive
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Exporter stopped.")
