# Monitor Bandwidth Mikrotik

Skrip analisis dan klasifikasi trafik antrean bandwidth Queue Tree maupun Simple Queue Mikrotik pada jaringan sekolah serta instansi pemerintah. Proyek ini membaca catatan log antrean dari berkas CSV, menerjemahkan kode profil QoS (`QOS-GURU-20M`, `QOS-TU-30M`, `QOS-SISWA-10M`, `QOS-LAB-50M`) menjadi kuota batas wajar (Mbps) dan prioritas paket, merekap pemakaian jam sibuk (`08:00` sampai `15:00`), serta melatih `RandomForestClassifier` untuk mendeteksi sesi padat.

Pada dataset sampel `data/log_queue_mikrotik.csv` (80 baris pengamatan lintas 4 profil antrean selama 4 hari kerja, dibagi 60 baris latih dan 20 baris uji terstratifikasi dengan `random_state=42`), evaluasi terukur pada `notebooks/analisis_qos_mikrotik.ipynb` menghasilkan `Akurasi=0.9`, `Presisi=0.8182`, `Recall=1.0`, dan `F1=0.9` dengan matriks konfusi `[[9, 2], [0, 9]]`. Angka tersebut berasal dari data sampel lokal sehingga pelatihan ulang tetap dibutuhkan bila memakai ekspor log RouterOS produksi dalam jangka panjang.

## Perangkat dan Pustaka

- Python 3.10+
- `pandas` dan `numpy` untuk pembersihan CSV serta rekap jam sibuk per profil
- `scikit-learn` untuk pelatihan `RandomForestClassifier` dan perhitungan metrik evaluasi
- `jupyter` dan `unittest` untuk notebook analisis serta pengujian unit pipeline

## Struktur Modul

| Jalur Berkas | Keterangan |
|---|---|
| `data/log_queue_mikrotik.csv` | Sampel 80 baris log antrean Mikrotik lintas 4 profil QoS dan 5 jendela jam |
| `src/pola_profil_queue.py` | Penerjemah kode profil QoS menjadi kuota batas wajar (Mbps), prioritas paket, dan rasio utilisasi |
| `src/analisis_antrean.py` | Pembersih baris log CSV, rekap jam sibuk per profil pelanggan, dan rekap beban per jam |
| `src/klasifikasi_kepadatan.py` | Pelatihan, evaluasi, dan prediksi sesi padat menggunakan `RandomForestClassifier` |
| `notebooks/analisis_qos_mikrotik.ipynb` | Notebook eksperimen rekap jam sibuk, bobot fitur, dan hasil evaluasi terukur |
| `tests/test_mikrotik_qos.py` | 7 skenario pengujian unit penerjemahan profil, pembersihan CSV, rekap jam sibuk, dan klasifikasi |

## Cara Menjalankan

```bash
pip install -r requirements.txt
python -m src.klasifikasi_kepadatan
python -m unittest discover -s tests -v
```

Untuk melihat analisis per profil dan hasil evaluasi secara interaktif, buka `notebooks/analisis_qos_mikrotik.ipynb` menggunakan Jupyter.

## Lisensi

Proyek ini menggunakan [Apache License 2.0](LICENSE).
