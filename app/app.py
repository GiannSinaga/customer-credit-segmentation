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

PERSONA = {
    0: ("Pembelanja One-off",
        "Tawarkan ubah transaksi besar jadi cicilan; pantau utilisasi."),
    1: ("Pengguna Pasif",
        "Aktivasi berbiaya ringan, misalnya autodebit tagihan rutin."),
    2: ("Penyicil Rajin Bayar Penuh",
        "Program loyalitas dan retensi."),
    3: ("Tenure Rendah",
        "Onboarding, edukasi biaya, tinjau limit setelah 12 bulan."),
    4: ("Pembelanja Dua Metode",
        "Pantau utilisasi, early warning, tawarkan cicilan bila perlu."),
    5: ("Pengguna Tarik Tunai",
        "Edukasi biaya; utilisasi tinggi: tahan limit, tawarkan cicilan."),
    6: ("Nasabah Belum Membayar",
        "Cek status akun dan saldo tersisa sebelum mencoba reaktivasi."),
    7: ("Pembelanja Menyicil",
        "Tawaran cicilan yang transparan dan pengingat pembayaran."),
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def safe_div(a, b):
    return a / b if b > 0 else 0


pipe = load_model()

st.title("Segmentasi Nasabah Kartu Kredit")

with st.form("form_nasabah"):
    data = {}
    for kolom, (label, awal, maks) in ISIAN.items():
        data[kolom] = st.number_input(
            label, min_value=0.0, max_value=maks, value=awal, format="%.6f"
        )
    send = st.form_submit_button("Prediksi")

if send:
    data["payment_ratio"] = safe_div(data["payments"], data["balance"])
    data["avg_purchase_per_trx"] = safe_div(
        data["purchases"], data["purchases_trx"]
    )
    input_data = pd.DataFrame([data])[FITUR]
    cluster = int(pipe.predict(input_data)[0])
    nama, tindakan = PERSONA[cluster]

    st.success(f"Cluster {cluster}: {nama}")
    st.write(f"Tindakan yang disarankan : {tindakan}")