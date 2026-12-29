# customer-credit-segmentation

Projek portofolio untuk clustering pengguna kartu kredit berdasarkan behaviour.

Tahapan Projek :

1. Data Acquisition and Cleaning
2. Exploratory Data Analysis
3. Feature Engineering
4. Data Preprocessing
5. Modelling
6. Evaluation

## Menjalankan pipeline dan aplikasi

Jalankan perintah dari root proyek di PowerShell:

```powershell
.\.venv\Scripts\python.exe src\train_pipeline.py
.\.venv\Scripts\python.exe -m streamlit run app\app.py
```

Pipeline K-Means final (k=8) disimpan di `models\pipeline_k8.joblib`.
