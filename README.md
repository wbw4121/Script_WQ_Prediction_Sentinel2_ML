# Script_WQ_Prediction_Sentinel2_ML
Script for satellite imagery (Sentinel 2) based water quality prediction using multi-algorithm machine learning
Prediksi Kualitas Air Sungai Kapuas Berbasis Citra Sentinel-2 dan Machine Learning

Skrip pengolahan dan analisis data untuk tesis:

Prediksi Kualitas Air Sungai Berbasis Citra Satelit Menggunakan Algoritme Machine Learning dengan Variasi Lebar Sungai dan Musim

English summary: Google Earth Engine and Python scripts used to pair Sentinel-2 surface reflectance and ERA5-Land meteorology with daily ONLIMO (automated water-quality monitoring) records on the Kapuas River, Indonesia, and to train and validate nine machine-learning regressors for eight water-quality parameters under random, temporal and leave-one-station-out (LOSO) cross-validation.

Isi repositori
No.	Skrip	Fungsi
1	GEE_akuisisi_kapuas.js	Akuisisi Sentinel-2 L2A Harmonized, masker awan Cloud Score+, masker air MNDWI ∩ JRC GSW, ekstraksi reflektansi di buffer, ERA5-Land, komposit musiman dan luas air untuk lebar sungai
2	qc_onlimo_kapuas.py	Kontrol kualitas data ONLIMO harian (Q1–Q10) dan EDA
3	tahap3_matchup_fitur.py	Pencocokan citra–ONLIMO (jendela 0, ±1, ±2 hari) dan penyusunan fitur
4	tahap5_pemodelan.py	Pemodelan 9 algoritme, seleksi fitur Spearman, tuning Optuna, ablasi M0–M3, nested CV, uji temporal, kontribusi fitur
5	tahap5b_nested.py	Nested CV ulangan dan baseline rata-rata stasiun
6	tahap5c_diagnostik_overfitting.py	Diagnostik overfitting
7	tahap6_prediksi_variabilitas.py	Prediksi di titik alur, area of applicability (AOA), variabilitas spasiotemporal
8	validasi_tiga_arah.py	Validasi model vs ONLIMO vs laboratorium
9	bandingkan_protokol.py	Perbandingan protokol acak dan LOSO terhadap laboratorium
10	analisis_dinamika.py	Pola hulu–hilir dan musiman ONLIMO; fungsi jarak dari muara
11	analisis_tss_musim.py	TSS musim kemarau vs hujan per stasiun
12	profil_longitudinal_model.py	Profil hulu–hilir hasil model
13	jalankan_semua.py	Menjalankan skrip 8–12 berurutan
14	uji_tambahan.py	Uji buffer pencocokan 0/1/2 hari, variabilitas antarhari, konfigurasi spektral saja
15  persamaan_linear.py menghasilkan persamaan linear untuk model PLS

tahap5_pemodelan.py dan analisis_dinamika.py diimpor oleh skrip lain. Letakkan semua skrip Python dalam satu folder dan jangan ubah namanya.

Kebutuhan perangkat lunak
Akun Google Earth Engine (untuk skrip nomor 1)
Python 3.10 atau lebih baru, dijalankan melalui JupyterLab atau terminal
QGIS (opsional) untuk mengolah dan memetakan keluaran prediksi titik

Pustaka Python yang dibutuhkan:

Pustaka	Kegunaan
numpy, pandas	pengolahan data tabel
scipy	uji statistik (Spearman, Wilcoxon, Kruskal–Wallis, uji-t) dan perhitungan lebar sungai
scikit-learn	MLR, PLS, Elastic Net, KNN, SVR, Random Forest, MLP, validasi silang, pipeline
xgboost, lightgbm	algoritme XGBoost dan LightGBM
optuna	optimasi hiperparameter (TPE + MedianPruner)
shap	kontribusi fitur model pohon
matplotlib	grafik dan peta
joblib	menyimpan dan memuat model
openpyxl	membaca data ONLIMO berformat Excel

Instalasi sekaligus:

pip install -r requirements.txt
Data

Data tidak disertakan di repositori ini.

Data	Sumber	Ketersediaan
ONLIMO harian (Datasetraw_ONLIMOkapuas.xlsx)	KLH/BPLH	atas permintaan ke KLH/BPLH
Uji laboratorium (manual_kapuas_terpilih.csv)	KLH/BPLH	atas permintaan ke KLH/BPLH
Sentinel-2 L2A Harmonized, Cloud Score+, JRC GSW, ERA5-Land	Google Earth Engine	terbuka, diakses lewat skrip nomor 1
Titik alur 1 km (kapuas_points_gee.csv)	dibuat penulis	atas permintaan
Cara menjalankan

Jalankan dari terminal di folder repositori, atau dari sel JupyterLab dengan awalan ! (misalnya !python qc_onlimo_kapuas.py ...). Nama folder keluaran di bawah sama dengan yang dipakai di tesis.

1. Akuisisi citra (Google Earth Engine)
Unggah kapuas_points_gee.csv ke GEE sebagai Table asset (Assets → New → CSV file).
Buka GEE_akuisisi_kapuas.js di GEE Code Editor dan ganti POINTS_ASSET dengan path aset Anda.
Klik Run, lalu jalankan semua task di tab Tasks.
Unduh 8 berkas CSV dari Google Drive ke folder GEE_Kapuas_claude/.
2. Kontrol kualitas ONLIMO
python qc_onlimo_kapuas.py --input Datasetraw_ONLIMOkapuas.xlsx --out hasil_qc
3. Pencocokan citra–ONLIMO dan penyusunan fitur
python tahap3_matchup_fitur.py --onlimo hasil_qc/onlimo_bersih.csv --gee GEE_Kapuas_claude --points kapuas_points_gee.csv --out hasil_tahap3
4. Pemodelan (protokol acak dan LOSO)
python tahap5_pemodelan.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json --protocol acak --skala normal --out hasil_tahap5acak_normal
python tahap5_pemodelan.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json --protocol grup --skala normal --out hasil_tahap5grup_normal

Setiap run dapat memakan waktu beberapa jam. Bila terhenti, jalankan ulang perintah yang sama; hasil yang sudah selesai dimuat dari folder _cache/.

5. Nested CV dan baseline
python tahap5b_nested.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json --run hasil_tahap5acak_normal --protocol acak --repeats 3
python tahap5b_nested.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json --run hasil_tahap5grup_normal --protocol grup
6. Diagnostik overfitting
python tahap5c_diagnostik_overfitting.py --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json --run hasil_tahap5grup_normal --protocol grup --run-acak hasil_tahap5acak_normal
7. Prediksi spasiotemporal dan peta DO
python tahap6_prediksi_variabilitas.py --run hasil_tahap5grup_normal --t3 hasil_tahap3 --train hasil_tahap3/dataset_latih_w1.csv --onlimo hasil_qc/onlimo_bersih.csv --points kapuas_points_gee.csv --out hasil_tahap6_grup --targets DO

Berkas prediksi_titik_musim_*.csv memuat kolom bujur dan lintang sehingga dapat langsung dibuka di QGIS.

8. Analisis lanjutan (validasi laboratorium, profil hulu–hilir, TSS musiman)
python jalankan_semua.py --tahap3 hasil_tahap3 --acak hasil_tahap5acak_normal --grup hasil_tahap5grup_normal --langkah validasi validasi_grup banding dinamika tss profil
9. Uji tambahan
python uji_tambahan.py variabilitas --onlimo hasil_qc/onlimo_bersih.csv --out hasil_uji_tambahan
python uji_tambahan.py jendela --data hasil_tahap3/dataset_latih_w2.csv --groups hasil_tahap3/grup_fitur.json --acak hasil_tahap5acak_normal --grup hasil_tahap5grup_normal --out hasil_uji_tambahan
python uji_tambahan.py spektral --data hasil_tahap3/dataset_latih_w1.csv --groups hasil_tahap3/grup_fitur.json --acak hasil_tahap5acak_normal --grup hasil_tahap5grup_normal --out hasil_uji_tambahan

Penjelasan seluruh argumen setiap skrip dapat dilihat dengan python <nama_skrip>.py --help.

Catatan metode
Jarak alur. Fitur chain_km pada model adalah jarak kumulatif dari titik awal setiap segmen jaringan sungai. Jarak dari muara Kapuas Kecil dihitung terpisah oleh analisis_dinamika.py dan hanya dipakai untuk analisis profil hulu–hilir.
Validasi silang dalam (tuning). Pada protokol acak, lipatan dalam dibagi acak (KFold 3). Pada protokol LOSO, lipatan dalam dibagi per stasiun (GroupKFold 3).
Reprodusibilitas. Seed acak ditetapkan 42 pada semua pembagian data dan model.
Penggunaan AI generatif

Skrip disusun dengan bantuan asisten AI generatif Claude (Anthropic). Rancangan penelitian, pemilihan data dan parameter, pelaksanaan, serta verifikasi seluruh keluaran dilakukan oleh penulis.

Lisensi

MIT License (lihat berkas LICENSE).
