"""Pengujian unit untuk penerjemahan profil queue, analisis antrean, dan klasifikasi kepadatan."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

AKAR_PROYEK = Path(__file__).resolve().parent.parent
if str(AKAR_PROYEK) not in sys.path:
    sys.path.insert(0, str(AKAR_PROYEK))

from src.analisis_antrean import (
    muat_dan_bersihkan_log,
    rekap_beban_per_jam,
    rekap_jam_sibuk_per_profil,
)
from src.klasifikasi_kepadatan import (
    latih_dan_evaluasi_kepadatan,
    prediksi_status_sesi,
    siapkan_dataset_qos,
)
from src.pola_profil_queue import (
    KOLOM_FITUR_QOS,
    terapkan_profil_queue,
    terjemahkan_kode_profil,
)


class TestMikrotikQos(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jalur_csv = AKAR_PROYEK / "data" / "log_queue_mikrotik.csv"

    def test_terjemahkan_kode_profil_baku_dan_normalisasi(self) -> None:
        guru = terjemahkan_kode_profil("qos-guru-20m")
        self.assertEqual(guru.kode_profil, "QOS-GURU-20M")
        self.assertEqual(guru.kuota_max_mbps, 20)
        self.assertAlmostEqual(guru.kuota_wajar_mbps, 14.0)
        self.assertEqual(guru.prioritas_paket, 4)

        tu = terjemahkan_kode_profil("QOS-TU-30M")
        self.assertEqual(tu.kuota_max_mbps, 30)
        self.assertAlmostEqual(tu.kuota_wajar_mbps, 22.5)
        self.assertEqual(tu.prioritas_paket, 2)

        siswa = terjemahkan_kode_profil("QOS-SISWA-10M")
        self.assertEqual(siswa.kuota_max_mbps, 10)
        self.assertAlmostEqual(siswa.kuota_wajar_mbps, 6.5)
        self.assertEqual(siswa.prioritas_paket, 7)

    def test_tolak_kode_profil_tidak_dikenal(self) -> None:
        with self.assertRaises(ValueError):
            terjemahkan_kode_profil("PROFIL-BEBAS")
        with self.assertRaises(ValueError):
            terjemahkan_kode_profil("QOS-GURU-0M")

    def test_muat_dan_bersihkan_log_menyaring_baris_cacat(self) -> None:
        konten = (
            "timestamp,nama_queue,kode_profil,perangkat_aktif,rate_unduh_mbps,rate_unggah_mbps,paket_drop_persen,latensi_gateway_ms,sesi_padat\n"
            "2026-11-02 09:30:00,qt-guru-lantai2,qos-guru-20m,25,15.2,4.1,1.2,24.0,1\n"
            "2026-11-02 10:00:00,sq-siswa-hotspot,QOS-SISWA-10M,-3,7.1,1.9,1.5,31.0,1\n"
            "waktu_rusak,sq-tu-administrasi,QOS-TU-30M,15,12.0,3.0,0.3,12.0,0\n"
            "2026-11-02 11:00:00,sq-tamu,PROFIL-SALAH,10,5.0,1.0,0.2,11.0,0\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            jalur_tmp = Path(tmpdir) / "uji_queue.csv"
            jalur_tmp.write_text(konten, encoding="utf-8")
            df_bersih = muat_dan_bersihkan_log(jalur_tmp)
            self.assertEqual(len(df_bersih), 1)
            self.assertEqual(df_bersih.loc[0, "kode_profil"], "QOS-GURU-20M")

    def test_rekap_jam_sibuk_dan_beban_per_jam(self) -> None:
        df = muat_dan_bersihkan_log(self.jalur_csv)
        self.assertGreaterEqual(len(df), 64)

        rekap_profil = rekap_jam_sibuk_per_profil(df)
        self.assertEqual(len(rekap_profil), 4)
        self.assertIn("QOS-SISWA-10M", set(rekap_profil["kode_profil"]))
        self.assertTrue((rekap_profil["sesi_jam_sibuk"] > 0).all())

        rekap_jam = rekap_beban_per_jam(df)
        self.assertGreaterEqual(len(rekap_jam), 4)
        self.assertIn(9, set(rekap_jam["jam"]))

    def test_terapkan_profil_queue_mempertahankan_indeks(self) -> None:
        df_awal = pd.DataFrame(
            [
                {
                    "timestamp": "2026-11-02 11:30:00",
                    "kode_profil": "QOS-TU-30M",
                    "rate_unduh_mbps": 24.0,
                }
            ],
            index=[12],
        )
        df_hasil = terapkan_profil_queue(df_awal)
        self.assertEqual(df_hasil.index.tolist(), [12])
        self.assertEqual(int(df_hasil.loc[12, "is_jam_sibuk"]), 1)
        self.assertEqual(int(df_hasil.loc[12, "melewati_kuota_wajar"]), 1)

    def test_siapkan_dataset_qos_tanpa_nilai_kosong(self) -> None:
        X, y, df_lengkap = siapkan_dataset_qos(self.jalur_csv)
        self.assertEqual(len(X), 80)
        self.assertEqual(len(y), len(df_lengkap))
        self.assertEqual(list(X.columns), list(KOLOM_FITUR_QOS))
        self.assertFalse(X.isna().any().any())

    def test_latih_random_forest_dan_prediksi_skenario(self) -> None:
        bundel = latih_dan_evaluasi_kepadatan(self.jalur_csv, proporsi_uji=0.25, random_state=42)
        self.assertEqual(bundel.jumlah_latih, 60)
        self.assertEqual(bundel.jumlah_uji, 20)
        self.assertGreaterEqual(bundel.evaluasi.akurasi, 0.8)
        self.assertGreaterEqual(bundel.evaluasi.f1, 0.8)

        profil_siswa = terjemahkan_kode_profil("QOS-SISWA-10M")
        sesi_padat = prediksi_status_sesi(
            bundel.model,
            {
                "perangkat_aktif": 54,
                "rate_unduh_mbps": 9.4,
                "rate_unggah_mbps": 2.6,
                "paket_drop_persen": 3.4,
                "latensi_gateway_ms": 48.0,
                "jam": 11,
                "is_jam_sibuk": 1,
                "kuota_max_mbps": profil_siswa.kuota_max_mbps,
                "kuota_wajar_mbps": profil_siswa.kuota_wajar_mbps,
                "prioritas_paket": profil_siswa.prioritas_paket,
                "rasio_utilisasi_unduh": 9.4 / profil_siswa.kuota_max_mbps,
            },
        )
        self.assertEqual(sesi_padat["status_sesi"], "Padat")
        self.assertGreater(float(sesi_padat["probabilitas_padat"]), 0.7)

        profil_tu = terjemahkan_kode_profil("QOS-TU-30M")
        sesi_normal = prediksi_status_sesi(
            bundel.model,
            {
                "perangkat_aktif": 9,
                "rate_unduh_mbps": 10.2,
                "rate_unggah_mbps": 2.4,
                "paket_drop_persen": 0.1,
                "latensi_gateway_ms": 10.5,
                "jam": 7,
                "is_jam_sibuk": 0,
                "kuota_max_mbps": profil_tu.kuota_max_mbps,
                "kuota_wajar_mbps": profil_tu.kuota_wajar_mbps,
                "prioritas_paket": profil_tu.prioritas_paket,
                "rasio_utilisasi_unduh": 10.2 / profil_tu.kuota_max_mbps,
            },
        )
        self.assertEqual(sesi_normal["status_sesi"], "Normal")
        self.assertLess(float(sesi_normal["probabilitas_padat"]), 0.3)


if __name__ == "__main__":
    unittest.main()
