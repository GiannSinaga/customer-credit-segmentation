from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "pipeline_k8.joblib"
FITUR = [
    "balance",
    "balance_frequency",
    "purchases_frequency",
    "oneoff_purchases",
    "installments_purchases",
    "cash_advance",
    "credit_limit",
    "payments",
    "prc_full_payment",
    "tenure",
    "payment_ratio",
    "avg_purchase_per_trx",
]
pipe = joblib.load(MODEL_PATH)

st.title("Segmentasi Nasabah Kartu Kredit")

# kolom: (label, nilai awal, batas maksimum)
ISIAN = {
    "balance": ("Saldo tagihan", 40.900749, None),
    "balance_frequency": ("Frekuensi saldo diperbarui (0-1)", 0.818182, 1.0),
    "purchases": ("Total pembelian", 95.4, None),
    "purchases_trx": ("Jumlah transaksi pembelian", 2.0, None),
    "purchases_frequency": ("Frekuensi pembelian (0-1)", 0.166667, 1.0),
    "oneoff_purchases": ("Pembelian sekali bayar", 0.0, None),
    "installments_purchases": ("Pembelian cicilan", 95.4, None),
    "cash_advance": ("Total tarik tunai", 0.0, None),
    "credit_limit": ("Limit kartu", 1000.0, None),
    "payments": ("Total pembayaran", 201.802084, None),
    "prc_full_payment": ("Porsi bayar penuh (0-1)", 0.0, 1.0),
    "tenure": ("Tenure (bulan)", 12.0, 12.0),
}

with st.form("form_nasabah"):
    data = {}
    for kolom, (label, awal, maks) in ISIAN.items():
        data[kolom] = st.number_input(
            label, min_value=0.0, max_value=maks, value=awal, format="%.6f"
        )
    kirim = st.form_submit_button("Prediksi")

if kirim:
    data["payment_ratio"] = (
        data["payments"] / data["balance"] if data["balance"] > 0 else 0
    )
    data["avg_purchase_per_trx"] = (
        data["purchases"] / data["purchases_trx"]
        if data["purchases_trx"] > 0
        else 0
    )
    input_data = pd.DataFrame([data])[FITUR]
    st.success(f"Cluster: {pipe.predict(input_data)[0]}")