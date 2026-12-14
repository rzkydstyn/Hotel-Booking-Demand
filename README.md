# 🏨 Analisis Faktor Pembatalan Reservasi Hotel (Hotel Booking Demand)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Preprocessing-F7931E?logo=scikit-learn&logoColor=white)

**Author:** Muhammad Rizky Destyanto  

---

## 📌 1. Latar Belakang & Tujuan Proyek
Industri perhotelan sangat bergantung pada pengelolaan reservasi karena tingkat hunian kamar berhubungan langsung dengan efisiensi operasional dan estimasi pendapatan. Tingkat pembatalan reservasi (*cancellation rate*) yang tinggi dapat mengganggu perencanaan alokasi kamar dan proyeksi finansial.

Proyek ini berfokus pada **eksplorasi dan persiapan data (*end-to-end data preprocessing*)** untuk mengidentifikasi karakteristik reservasi yang berkaitan dengan pembatalan menggunakan dataset **Hotel Booking Demand**. 

### Pertanyaan Analisis Utama:
1. Bagaimana distribusi reservasi dan tingkat pembatalan berdasarkan jenis hotel (*City Hotel* vs. *Resort Hotel*)?
2. Sejauh mana jarak waktu pemesanan (`lead_time`) berkorelasi dengan status pembatalan?
3. Bagaimana pola pembatalan berdasarkan segmen pasar (`market_segment`) dan tipe deposit (`deposit_type`)?
4. Variabel numerik apa saja yang memiliki korelasi paling kuat dengan pembatalan (`is_canceled`)?
5. Bagaimana mempersiapkan dataset yang bersih, bebas dari anomali, dan siap untuk tahap pemodelan (*Machine Learning*) tanpa risiko *data leakage*?

> **Catatan Metodologi:** Analisis ini bersifat deskriptif dan eksploratif. Korelasi yang ditemukan merepresentasikan hubungan statistik dalam data historis dan tidak diinterpretasikan sebagai hubungan sebab-akibat (*causality*).

---

## 📊 2. Ringkasan Dataset
* **Sumber Data:** Hotel Booking Demand Dataset (Kaggle)
* **Periode Data:** 2015 – 2017
* **Dimensi Awal:** `119.390` baris dan `32` kolom (kombinasi variabel numerik dan kategorikal)
* **Dimensi Setelah Pembersihan:** `87.396` baris dan `32` kolom

---

## 🔍 3. Key Insights (Exploratory Data Analysis)

Berdasarkan proses eksplorasi data, ditemukan beberapa pola bisnis yang signifikan:

### A. Perbandingan Jenis Hotel
* **City Hotel** mendominasi jumlah pemesanan (79.330 reservasi) dibandingkan **Resort Hotel** (40.060 reservasi).
* Namun, **City Hotel** memiliki tingkat pembatalan yang jauh lebih tinggi (**41,73%**) dibandingkan **Resort Hotel** (**27,76%**).

### B. Pengaruh Segmen Pasar & Tipe Deposit
* **Segmen Pasar (`market_segment`):** Pemesanan melalui segmen *Groups* memiliki tingkat pembatalan tertinggi (**61,06%**), diikuti oleh *Online TA* (**36,72%**) dan *Offline TA/TO* (**34,32%**). Pemesanan langsung (*Direct*) memiliki tingkat pembatalan yang jauh lebih rendah (**15,34%**).
* **Tipe Deposit (`deposit_type`):** Reservasi dengan kategori *Non Refund* tercatat memiliki tingkat pembatalan ekstrem sebesar **99,36%**, sedangkan *No Deposit* berada di angka **28,38%**.

### C. Analisis Korelasi terhadap Pembatalan (`is_canceled`)
* **Korelasi Positif Terkuat (`lead_time`: $+0,293$):** Semakin jauh jarak waktu antara tanggal pemesanan dan tanggal kedatangan, semakin tinggi kecenderungan reservasi tersebut dibatalkan.
* **Korelasi Negatif Terkuat (`total_of_special_requests`: $-0,235$):** Pelanggan yang mengajukan permintaan khusus (seperti lokasi kamar atau fasilitas tambahan) cenderung jauh lebih kecil kemungkinannya untuk membatalkan reservasi.

---

## 🧹 4. Data Cleaning & Preprocessing

Untuk memastikan kualitas data yang optimal sebelum tahap rekayasa fitur, beberapa langkah pembersihan diterapkan:

1. **Penanganan *Missing Values*:**
   * `company` (112.593 hilang) & `agent` (16.340 hilang): Diisi dengan `0` (merepresentasikan pemesanan tanpa perantara agen/perusahaan).
   * `country` (488 hilang): Diisi dengan label `"Unknown"` untuk mempertahankan observasi tanpa asumsi geografis.
   * `children` (4 hilang): Diisi dengan `0`.
2. **Penghapusan Duplikasi:** Menghapus `31.994` baris duplikat identik agar tidak terjadi bias perhitungan distribusi data.
3. **Penanganan Nilai Tidak Valid:** Ditemukan nilai tarif harian (`adr`) negatif sebesar `$-6,38$`. Nilai ini dikonversi menjadi `NaN` dan diimputasi menggunakan nilai **median** karena lebih tahan terhadap *outlier*.
4. **Penanganan *Outlier* (IQR Clipping):** Menggunakan metode *Interquartile Range* (IQR) untuk melakukan *clipping* pada nilai ekstrem variabel `lead_time` (batas atas $373$ hari) dan `adr` tanpa membuang baris data secara keseluruhan.

---

## ⚙️ 5. Feature Engineering & Feature Selection

### A. Feature Engineering
Diciptakan **5 fitur baru** yang lebih informatif untuk merepresentasikan perilaku pelanggan dan nilai transaksi:

| Nama Fitur Baru | Formula / Logika | Tujuan Bisnis |
| :--- | :--- | :--- |
| `total_stay` | `stays_in_weekend_nights + stays_in_week_nights` | Mengukur total durasi menginap tamu dalam satu metrik. |
| `total_guests` | `adults + children + babies` | Mengetahui total kapasitas tamu dalam satu reservasi. |
| `total_previous_bookings` | `previous_cancellations + previous_bookings_not_canceled` | Mengukur total riwayat interaksi/loyalitas pelanggan sebelumnya. |
| `estimated_booking_value` | `adr` $\times$ `total_stay` | Mengestimasi potensi nilai finansial dari setiap reservasi. |
| `room_changed` | `1` jika `reserved_room_type` $\neq$ `assigned_room_type`, else `0` | Mengidentifikasi apakah terjadi perubahan tipe kamar saat kedatangan. |

### B. Feature Selection & Pencegahan *Data Leakage*
Pemilihan fitur dilakukan dengan menggabungkan hasil analisis korelasi dan pertimbangan domain bisnis perhotelan:
* **Pencegahan *Data Leakage*:** Variabel `reservation_status` dan `reservation_status_date` **dieliminasi** dari kandidat fitur karena mencatat status akhir setelah kejadian pembatalan terjadi. Menyertakannya akan menyebabkan kebocoran informasi target pada pemodelan.
* **Fitur Terpilih Akhir (14 Fitur):** `lead_time`, `hotel`, `market_segment`, `deposit_type`, `total_stay`, `total_guests`, `total_previous_bookings`, `room_changed`, `adr`, `booking_changes`, `previous_cancellations`, `is_repeated_guest`, `required_car_parking_spaces`, dan `total_of_special_requests`.

---

## 📁 6. Struktur Proyek & Checkpoint Data

Alur kerja proyek ini menghasilkan tiga tahapan dataset utama yang siap digunakan untuk pemodelan *Machine Learning* (klasifikasi prediksi pembatalan):

```text
├── data/
│   ├── hotel_bookings.csv                     # Dataset mentah awal (119.390 baris)
│   ├── hotel_bookings_clean.csv               # Dataset setelah proses cleaning (87.396 baris)
│   └── hotel_bookings_feature_engineered.csv  # Dataset akhir siap modeling (dengan 5 fitur baru)
├── notebooks/
│   └── hotel_booking_eda_preprocessing.ipynb  # Kode sumber lengkap analisis & preprocessing
└── README.md                                  # Dokumentasi proyek
```

---

## 🚀 7. Langkah Selanjutnya (Future Work)
Dataset akhir telah siap secara struktural untuk tahap pengembangan model prediktif:
* Melakukan *One-Hot Encoding* untuk variabel kategorikal dan *Standard Scaling* untuk variabel numerik.
* Membangun dan mengevaluasi model klasifikasi (*Logistic Regression*, *Random Forest*, *XGBoost*) untuk memprediksi probabilitas pembatalan reservasi secara *real-time*.
* Merancang rekomendasi strategi *overbooking* atau kebijakan deposit berdasarkan segmen risiko pelanggan.