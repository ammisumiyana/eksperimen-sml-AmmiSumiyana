# 🫀 Heart Disease ML System — SMSML Submission
**Nama Siswa:** Ammii  
**Dataset:** Heart Disease UCI  
**Target:** Advanced Level (⭐⭐⭐⭐⭐)

---

## 📁 Struktur Submission

```
SMSML_Ammii/
├── Eksperimen_SML_Ammii.txt          ← Link GitHub Kriteria 1
├── Workflow-CI.txt                    ← Link GitHub Kriteria 3
├── Membangun_model/
│   ├── modelling.py                   ← Basic: autolog
│   ├── modelling_tuning.py            ← Advanced: manual logging + DagsHub
│   ├── heart_disease_preprocessing/   ← Dataset preprocessed
│   ├── screenshoot_dashboard.jpg
│   ├── screenshoot_artifak.jpg
│   ├── requirements.txt
│   └── DagsHub.txt
└── Monitoring dan Logging/
    ├── 1.bukti_serving/
    ├── 2.prometheus.yml
    ├── 3.prometheus_exporter.py       ← 14 custom metrics
    ├── 4.bukti monitoring Prometheus/
    ├── 5.bukti monitoring Grafana/    ← 10+ metrics
    ├── 6.bukti alerting Grafana/      ← 3 alerting rules
    └── 7.inference.py                 ← FastAPI serving
```


## 🛠️ Cara Menjalankan

### 1. Preprocessing
```bash
cd preprocessing/
python automate_Ammii.py
```

### 2. Training dengan MLflow
```bash
# Basic
mlflow server --host 127.0.0.1 --port 5000 &
python modelling.py

# Advanced (DagsHub)
export DAGSHUB_USER_TOKEN=<your_token>
python modelling_tuning.py
```

### 3. MLflow Project
```bash
mlflow run MLProject/ -P n_estimators=200 --env-manager=local
```

### 4. Serving
```bash
# Option A: MLflow serve
mlflow models serve -m "runs:/<run_id>/model" -p 5001 --no-conda

# Option B: FastAPI
pip install fastapi uvicorn
python 7.inference.py
```

### 5. Monitoring
```bash
# Start Prometheus exporter
python 3.prometheus_exporter.py

# Start Prometheus (Docker)
docker run -p 9090:9090 -v ./2.prometheus.yml:/etc/prometheus/prometheus.yml prom/prometheus

# Start Grafana (Docker)
docker run -p 3000:3000 grafana/grafana
```

---

## 📊 Model Performance

| Metric     | Value  |
|------------|--------|
| Accuracy   | 0.872  |
| Precision  | 0.875  |
| Recall     | 0.868  |
| F1-Score   | 0.870  |
| ROC-AUC    | 0.930  |

---

## 🔗 Links

- GitHub Eksperimen: https://github.com/ammisumiyana/eksperimen-sml-AmmiSumiyana
- GitHub Workflow-CI: https://github.com/ammisumiyana/Workflow-CI-AmmiSumiyana
- DagsHub: https://dagshub.com/ammii/MSML-HeartDisease
- Docker Hub: https://hub.docker.com/r/ammii/heart-disease-ml
