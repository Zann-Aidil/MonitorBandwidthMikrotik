"""Pelatihan dan evaluasi model RandomForestClassifier untuk klasifikasi sesi padat antrean Mikrotik."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.analisis_antrean import muat_dan_bersihkan_log
from src.pola_profil_queue import KOLOM_FITUR_QOS, terapkan_profil_queue


@dataclass(frozen=True)
class HasilEvaluasiKlasifikasi:
    nama_model: str
    akurasi: float
    presisi: float
    recall: float
    f1: float
    matriks_konfusi: list[list[int]]


@dataclass
class BundelKlasifikasi:
    jumlah_baris: int
    jumlah_latih: int
    jumlah_uji: int
    evaluasi: HasilEvaluasiKlasifikasi
    model: RandomForestClassifier
    bobot_fitur: dict[str, float]


def siapkan_dataset_qos(jalur_csv: str | Path) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Memuat CSV log Mikrotik dan menyusun matriks fitur numerik untuk klasifikasi kepadatan."""
    df_bersih = muat_dan_bersihkan_log(jalur_csv)
    df_lengkap = terapkan_profil_queue(df_bersih)
    X = df_lengkap.loc[:, list(KOLOM_FITUR_QOS)]
    y = df_lengkap["sesi_padat"]
    return X, y, df_lengkap


def latih_dan_evaluasi_kepadatan(
    jalur_csv: str | Path,
    proporsi_uji: float = 0.25,
    random_state: int = 42,
) -> BundelKlasifikasi:
    """Melatih RandomForestClassifier pada data log antrean dan menghitung metrik evaluasi pada data uji."""
    X, y, _ = siapkan_dataset_qos(jalur_csv)
    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X,
        y,
        test_size=proporsi_uji,
        random_state=random_state,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=6,
        random_state=random_state,
    )
    model.fit(X_latih, y_latih)
    y_pred = model.predict(X_uji)

    evaluasi = HasilEvaluasiKlasifikasi(
        nama_model="RandomForestClassifier",
        akurasi=round(float(accuracy_score(y_uji, y_pred)), 4),
        presisi=round(float(precision_score(y_uji, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_uji, y_pred, zero_division=0)), 4),
        f1=round(float(f1_score(y_uji, y_pred, zero_division=0)), 4),
        matriks_konfusi=confusion_matrix(y_uji, y_pred).tolist(),
    )

    bobot_fitur = {
        nama: round(float(nilai), 4)
        for nama, nilai in sorted(
            zip(KOLOM_FITUR_QOS, model.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    return BundelKlasifikasi(
        jumlah_baris=len(X),
        jumlah_latih=len(X_latih),
        jumlah_uji=len(X_uji),
        evaluasi=evaluasi,
        model=model,
        bobot_fitur=bobot_fitur,
    )


def prediksi_status_sesi(
    model: RandomForestClassifier,
    fitur_sesi: dict[str, float | int],
) -> dict[str, object]:
    """Memprediksi apakah satu sesi antrean termasuk kondisi Padat atau Normal beserta probabilitasnya."""
    df_satu = pd.DataFrame([{kolom: fitur_sesi[kolom] for kolom in KOLOM_FITUR_QOS}])
    label = int(model.predict(df_satu)[0])
    probabilitas = float(model.predict_proba(df_satu)[0][1])
    return {
        "kode_kelas": label,
        "status_sesi": "Padat" if label == 1 else "Normal",
        "probabilitas_padat": round(probabilitas, 4),
    }


if __name__ == "__main__":
    akar = Path(__file__).resolve().parent.parent
    bundel = latih_dan_evaluasi_kepadatan(akar / "data" / "log_queue_mikrotik.csv")
    ev = bundel.evaluasi
    print(f"Total baris: {bundel.jumlah_baris} (latih={bundel.jumlah_latih}, uji={bundel.jumlah_uji})")
    print(
        f"{ev.nama_model}: Akurasi={ev.akurasi} | Presisi={ev.presisi} | "
        f"Recall={ev.recall} | F1={ev.f1}"
    )
    print("Matriks konfusi:", ev.matriks_konfusi)
    print("Bobot fitur:", bundel.bobot_fitur)
