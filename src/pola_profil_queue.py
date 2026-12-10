"""Penerjemah kode profil antrean bandwidth Mikrotik menjadi kuota batas wajar dan prioritas paket."""

import re
from dataclasses import dataclass

import pandas as pd

POLA_PROFIL_QUEUE = re.compile(r"^QOS-(GURU|TU|SISWA|LAB)-(\d{1,3})M$")

PROFIL_QOS_BAKU: dict[str, tuple[str, float, int, str]] = {
    "GURU": ("Ruang Guru dan Pengajar", 0.70, 4, "Pendidikan"),
    "TU": ("Tata Usaha dan Layanan Publik", 0.75, 2, "Administrasi"),
    "SISWA": ("Hotspot Siswa dan Pengunjung", 0.65, 7, "Umum"),
    "LAB": ("Laboratorium Komputer", 0.80, 3, "Praktikum"),
}

KOLOM_FITUR_QOS: tuple[str, ...] = (
    "perangkat_aktif",
    "rate_unduh_mbps",
    "rate_unggah_mbps",
    "paket_drop_persen",
    "latensi_gateway_ms",
    "jam",
    "is_jam_sibuk",
    "kuota_max_mbps",
    "kuota_wajar_mbps",
    "prioritas_paket",
    "rasio_utilisasi_unduh",
)


@dataclass(frozen=True)
class ProfilQueueTerjemahan:
    kode_profil: str
    nama_profil: str
    kategori_pengguna: str
    kuota_max_mbps: int
    kuota_wajar_mbps: float
    prioritas_paket: int


def terjemahkan_kode_profil(kode_profil: str) -> ProfilQueueTerjemahan:
    """Memetakan kode profil QoS Mikrotik menjadi kuota batas wajar (Mbps) dan prioritas paket (1 tertinggi, 8 terendah)."""
    kode_bersih = str(kode_profil).strip().upper()
    cocok = POLA_PROFIL_QUEUE.match(kode_bersih)
    if not cocok:
        raise ValueError(f"Format kode_profil tidak dikenal: '{kode_profil}'")

    kelompok = cocok.group(1)
    kuota_max_mbps = int(cocok.group(2))
    if kuota_max_mbps <= 0:
        raise ValueError(f"Kapasitas Mbps pada kode_profil harus positif: '{kode_profil}'")

    nama_profil, rasio_wajar, prioritas_paket, kategori_pengguna = PROFIL_QOS_BAKU[kelompok]
    kuota_wajar_mbps = round(kuota_max_mbps * rasio_wajar, 2)

    return ProfilQueueTerjemahan(
        kode_profil=kode_bersih,
        nama_profil=nama_profil,
        kategori_pengguna=kategori_pengguna,
        kuota_max_mbps=kuota_max_mbps,
        kuota_wajar_mbps=kuota_wajar_mbps,
        prioritas_paket=prioritas_paket,
    )


def terapkan_profil_queue(df: pd.DataFrame) -> pd.DataFrame:
    """Memperkaya DataFrame log queue dengan kuota batas wajar, prioritas paket, dan penanda jam sibuk."""
    hasil = df.copy()
    rekaman = [
        terjemahkan_kode_profil(str(kode)).__dict__
        for kode in hasil["kode_profil"]
    ]
    df_profil = pd.DataFrame(rekaman, index=hasil.index)
    for kolom in ("nama_profil", "kategori_pengguna", "kuota_max_mbps", "kuota_wajar_mbps", "prioritas_paket"):
        hasil[kolom] = df_profil[kolom]

    if "timestamp" in hasil.columns:
        waktu = pd.to_datetime(hasil["timestamp"])
        hasil["jam"] = waktu.dt.hour.astype(int)
        hasil["is_jam_sibuk"] = ((hasil["jam"] >= 8) & (hasil["jam"] <= 15)).astype(int)

    if "rate_unduh_mbps" in hasil.columns:
        hasil["rasio_utilisasi_unduh"] = (
            hasil["rate_unduh_mbps"] / hasil["kuota_max_mbps"]
        ).round(4)
        hasil["melewati_kuota_wajar"] = (
            hasil["rate_unduh_mbps"] > hasil["kuota_wajar_mbps"]
        ).astype(int)

    return hasil
