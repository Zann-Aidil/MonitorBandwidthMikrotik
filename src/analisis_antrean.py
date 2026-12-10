"""Pembersihan log antrean Mikrotik CSV dan rekap pemakaian jam sibuk per profil pelanggan."""

from pathlib import Path

import pandas as pd

from src.pola_profil_queue import POLA_PROFIL_QUEUE, terapkan_profil_queue

KOLOM_WAJIB: tuple[str, ...] = (
    "timestamp",
    "nama_queue",
    "kode_profil",
    "perangkat_aktif",
    "rate_unduh_mbps",
    "rate_unggah_mbps",
    "paket_drop_persen",
    "latensi_gateway_ms",
    "sesi_padat",
)


def muat_dan_bersihkan_log(jalur_csv: str | Path) -> pd.DataFrame:
    """Membaca berkas CSV log antrean Mikrotik dan menyaring baris cacat atau di luar rentang wajar."""
    df = pd.read_csv(jalur_csv)
    kolom_kurang = [kolom for kolom in KOLOM_WAJIB if kolom not in df.columns]
    if kolom_kurang:
        raise ValueError(f"Kolom wajib tidak ditemukan pada CSV: {', '.join(kolom_kurang)}")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["nama_queue"] = df["nama_queue"].astype(str).str.strip()
    df["kode_profil"] = df["kode_profil"].astype(str).str.strip().str.upper()

    kolom_numerik = (
        "perangkat_aktif",
        "rate_unduh_mbps",
        "rate_unggah_mbps",
        "paket_drop_persen",
        "latensi_gateway_ms",
        "sesi_padat",
    )
    for kolom in kolom_numerik:
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    valid_profil = df["kode_profil"].str.match(POLA_PROFIL_QUEUE, na=False)
    kondisi_valid = (
        df["timestamp"].notna()
        & (df["nama_queue"] != "")
        & valid_profil
        & df["perangkat_aktif"].notna()
        & (df["perangkat_aktif"] > 0)
        & df["rate_unduh_mbps"].notna()
        & (df["rate_unduh_mbps"] >= 0)
        & df["rate_unggah_mbps"].notna()
        & (df["rate_unggah_mbps"] >= 0)
        & df["paket_drop_persen"].notna()
        & (df["paket_drop_persen"] >= 0)
        & df["latensi_gateway_ms"].notna()
        & (df["latensi_gateway_ms"] > 0)
        & df["sesi_padat"].isin([0, 1])
    )

    df_bersih = df.loc[kondisi_valid].copy()
    df_bersih["perangkat_aktif"] = df_bersih["perangkat_aktif"].astype(int)
    df_bersih["sesi_padat"] = df_bersih["sesi_padat"].astype(int)
    return df_bersih.reset_index(drop=True)


def rekap_jam_sibuk_per_profil(df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun rekap pemakaian jam sibuk (08:00-15:00) dan pelanggaran kuota wajar per profil."""
    df_kaya = terapkan_profil_queue(df)
    df_sibuk = df_kaya.loc[df_kaya["is_jam_sibuk"] == 1]

    ringkasan_sibuk = (
        df_sibuk.groupby("kode_profil", as_index=False)
        .agg(
            sesi_jam_sibuk=("timestamp", "count"),
            rata_unduh_sibuk_mbps=("rate_unduh_mbps", "mean"),
        )
    )

    ringkasan_total = (
        df_kaya.groupby(["kode_profil", "nama_profil", "kuota_wajar_mbps", "prioritas_paket"], as_index=False)
        .agg(
            total_sesi=("timestamp", "count"),
            maks_unduh_mbps=("rate_unduh_mbps", "max"),
            rata_drop_persen=("paket_drop_persen", "mean"),
            sesi_melewati_wajar=("melewati_kuota_wajar", "sum"),
            jumlah_sesi_padat=("sesi_padat", "sum"),
        )
    )

    gabungan = ringkasan_total.merge(ringkasan_sibuk, on="kode_profil", how="left")
    gabungan["sesi_jam_sibuk"] = gabungan["sesi_jam_sibuk"].fillna(0).astype(int)
    gabungan["rata_unduh_sibuk_mbps"] = gabungan["rata_unduh_sibuk_mbps"].fillna(0.0).round(2)
    gabungan["maks_unduh_mbps"] = gabungan["maks_unduh_mbps"].round(2)
    gabungan["rata_drop_persen"] = gabungan["rata_drop_persen"].round(2)

    urutan_kolom = [
        "kode_profil",
        "nama_profil",
        "kuota_wajar_mbps",
        "prioritas_paket",
        "total_sesi",
        "sesi_jam_sibuk",
        "rata_unduh_sibuk_mbps",
        "maks_unduh_mbps",
        "rata_drop_persen",
        "sesi_melewati_wajar",
        "jumlah_sesi_padat",
    ]
    return (
        gabungan[urutan_kolom]
        .sort_values(by=["jumlah_sesi_padat", "rata_unduh_sibuk_mbps"], ascending=False)
        .reset_index(drop=True)
    )


def rekap_beban_per_jam(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung rata-rata trafik unduh, latensi gateway, dan kejadian padat menurut jam pengamatan."""
    df_kaya = terapkan_profil_queue(df)
    rekap = (
        df_kaya.groupby("jam", as_index=False)
        .agg(
            jumlah_sampel=("timestamp", "count"),
            rata_perangkat=("perangkat_aktif", "mean"),
            rata_unduh_mbps=("rate_unduh_mbps", "mean"),
            rata_latensi_ms=("latensi_gateway_ms", "mean"),
            jumlah_sesi_padat=("sesi_padat", "sum"),
        )
        .sort_values("jam")
        .reset_index(drop=True)
    )
    rekap["rata_perangkat"] = rekap["rata_perangkat"].round(1)
    rekap["rata_unduh_mbps"] = rekap["rata_unduh_mbps"].round(2)
    rekap["rata_latensi_ms"] = rekap["rata_latensi_ms"].round(2)
    return rekap
