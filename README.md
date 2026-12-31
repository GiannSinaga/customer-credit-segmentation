# Customer Credit Segmentation

Perusahaan penyedia layanan kartu kredit perlu melakukan manajemen risiko kredit baik untuk menentukan strategi pemasaran yang tepat sasaran. Basis data nasabah yang besar dengan perilaku penggunaan yang sangat beragam dapat menjadi dasar acuan untuk mengidentifikasi karakteristik nasabah pada periode tertentu.

Data penggunaan kartu kredit dapat digunakan untuk segmentasi berbasis data (clustering) yang memungkinkan perusahaan memahami nasabah secara lebih terstruktur sehingga dapat mengambil keputusan yang lebih tepat sasaran.

Proyek bertujuan untuk membangun model clustering pengguna kartu kredit berdasarkan perilaku.

**Tahapan :**

1. Data Acquisition and Cleaning
2. Exploratory Data Analysis
3. Feature Engineering
4. Data Preprocessing
5. Modelling
6. Evaluation

Model K-Means dibangun dengan 8 cluster dan 8950 data nasabah. Dataset akhir berjumlah 12 fitur termasuk 2 tambahan fitur baru.

**K = 8 dipilih dengan kombinasi nilai metrik terbaik diantara jumlah cluster lain yang meliputi** :

**_Silhouette_** = 0.244\
**_Davies-Bouldin_** = 1.373\
**_Calinski Harabasz_** = 1775.349\
**Rata-rata** **_Adjusted Rand Index_** **(ARI)** = 0.952

## Segmentasi

**Cluster 0 :** Pembelanja One-off

**Cluster 1 :** Pengguna Pasif

**Cluster 2 :** Penyicil Rajin Bayar Penuh

**Cluster 3 :** Tenure Rendah

**Cluster 4 :** Pembelanja Dua Metode

**Cluster 5 :** Pengguna Tarik Tunai

**Cluster 6 :** Nasabah Belum Membayar

**Cluster 7 :** Pembelanja Menyicil

## Project Links

Presentation File : https://canva.link/xk7csy2siyee3c6

Streamlit : https://customer-credit-segmentation.streamlit.app/

Data Source : https://www.kaggle.com/datasets/arjunbhasin2013/ccdata/data
