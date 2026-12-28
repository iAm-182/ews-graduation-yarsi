"""Generator data mahasiswa sintetis untuk pipeline EWS Kelulusan TI YARSI.

Script ini menghasilkan dataset sintetis yang reproducible (seed=42) dengan
schema mentah identik terhadap template KHS semester 1-4 pada proyek asli
Kelompok X3M, tanpa memuat data privat mahasiswa.

Output default: data/raw/synthetic_students.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_N_SAMPLES = 284
DEFAULT_SEED = 42
DEFAULT_OUTPUT_PATH = Path("data/raw/synthetic_students.csv")

MK_COLUMNS = [
    "MK_BASDAT",
    "MK_DDJ",
    "MK_DDP",
    "MK_DPW",
    "MK_IMK",
    "MK_KB",
    "MK_MATDIS",
    "MK_MATKOM",
    "MK_ORKOM",
    "MK_PBO",
    "MK_PBP",
    "MK_PDT",
    "MK_RDP",
    "MK_SDDP",
    "MK_STATPROB",
]


def generate_synthetic_students(
    n_samples: int = DEFAULT_N_SAMPLES,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Bangun DataFrame mahasiswa sintetis dengan konsistensi akademik internal.

    Parameters
    ----------
    n_samples : int, default=284
        Jumlah baris mahasiswa sintetis yang dihasilkan.
    seed : int, default=42
        Random seed tetap agar hasil identik di setiap eksekusi.

    Returns
    -------
    pd.DataFrame
        Dataset mentah berisi identitas sintetis, KHS kumulatif smt 1-4,
        15 nilai mata kuliah (0-100, sebagian kecil NaN), dan `target_berisiko`.
    """
    rng = np.random.default_rng(seed)

    # 1. Identitas sintetis (format NPM TI YARSI: 140 + angkatan + 3 digit urut)
    n_2020 = n_samples // 3 + (1 if n_samples % 3 > 0 else 0)
    n_2021 = n_samples // 3 + (1 if n_samples % 3 > 1 else 0)
    n_2022 = n_samples - n_2020 - n_2021
    cohorts = np.array([2020] * n_2020 + [2021] * n_2021 + [2022] * n_2022)
    rng.shuffle(cohorts)

    cohort_counters = {2020: 0, 2021: 0, 2022: 0}
    npms = []
    for yr in cohorts:
        cohort_counters[int(yr)] += 1
        npms.append(f"140{yr}{cohort_counters[int(yr)]:03d}")

    names = [f"Mahasiswa_Sintetis_{i:03d}" for i in range(1, n_samples + 1)]

    # 2. Profil performa laten (2 kelompok dengan overlap alami)
    is_struggling = rng.random(n_samples) < 0.49
    base_ability = np.where(
        is_struggling,
        rng.normal(loc=-0.85, scale=0.65, size=n_samples),
        rng.normal(loc=0.95, scale=0.50, size=n_samples),
    )
    late_trend = rng.normal(loc=0.0, scale=0.30, size=n_samples) - np.where(
        is_struggling, 0.25, 0.0
    )

    # 3. IPS semester 1-4 (skala 0.00 - 4.00)
    ips_mat = np.zeros((n_samples, 4), dtype=float)
    for smt in range(4):
        trend_weight = 0.0 if smt < 2 else (0.5 if smt == 2 else 1.0)
        raw_ips = (
            2.95
            + 0.58 * base_ability
            + trend_weight * late_trend
            + rng.normal(0.0, 0.22, size=n_samples)
        )
        ips_mat[:, smt] = np.round(np.clip(raw_ips, 0.0, 4.0), 2)

    # 4. SKS Lulus & Tidak Lulus per semester -> kumulatif monotonik naik
    sks_lulus_delta = np.zeros((n_samples, 4), dtype=int)
    sks_gagal_delta = np.zeros((n_samples, 4), dtype=int)

    for smt in range(4):
        ips_t = ips_mat[:, smt]
        expected_lulus = np.where(
            ips_t >= 3.0,
            21.2 + rng.normal(0.0, 1.2, size=n_samples),
            np.where(
                ips_t >= 2.2,
                16.0 + 3.0 * (ips_t - 2.2) + rng.normal(0.0, 2.2, size=n_samples),
                9.5 + 3.0 * ips_t + rng.normal(0.0, 3.0, size=n_samples),
            ),
        )
        # Simulasi sebagian kecil kasus semester antara (>24 SKS)
        sp_mask = (ips_t >= 3.2) & (rng.random(n_samples) < 0.04)
        expected_lulus = np.where(sp_mask, expected_lulus + 4.0, expected_lulus)

        # Simulasi sebagian kecil semester cuti/tidak aktif (0 SKS) di smt 3-4
        inactive_mask = (smt >= 2) & (ips_t < 1.6) & (rng.random(n_samples) < 0.15)
        expected_lulus = np.where(inactive_mask, 0.0, expected_lulus)

        sks_lulus_delta[:, smt] = np.clip(np.rint(expected_lulus), 0, 26).astype(int)
        ips_mat[:, smt] = np.where(inactive_mask, 0.0, ips_mat[:, smt])

        expected_gagal = np.where(
            inactive_mask,
            0.0,
            np.where(
                ips_t >= 3.2,
                rng.choice([0, 0, 0, 0, 2, 3], size=n_samples),
                np.maximum(
                    0.0,
                    9.5 - 2.8 * ips_t + rng.normal(0.0, 2.0, size=n_samples),
                ),
            ),
        )
        sks_gagal_delta[:, smt] = np.clip(np.rint(expected_gagal), 0, 15).astype(int)

    sks_lulus_cum = np.cumsum(sks_lulus_delta, axis=1)
    sks_gagal_cum = np.cumsum(sks_gagal_delta, axis=1)

    # 5. 15 nilai Mata Kuliah (0 - 100), berkorelasi dengan IPS + sebagian NaN
    mean_ips = ips_mat.mean(axis=1)
    mk_data = {}
    for mk_col in MK_COLUMNS:
        mk_difficulty = rng.normal(0.0, 2.5)
        mk_scores = (
            18.0
            + 19.5 * mean_ips
            + mk_difficulty
            + rng.normal(0.0, 7.5, size=n_samples)
        )
        mk_scores = np.round(np.clip(mk_scores, 0.0, 100.0), 1)

        miss_prob = np.where(mean_ips >= 2.8, 0.04, 0.14)
        mk_scores[rng.random(n_samples) < miss_prob] = np.nan
        mk_data[mk_col] = mk_scores

    # 6. Label target probabilistik berbasis performa teramati (fungsi sigmoid)
    total_sks_lulus = sks_lulus_cum[:, 3]
    total_sks_gagal = sks_gagal_cum[:, 3]
    rasio_lulus = total_sks_lulus / np.maximum(total_sks_lulus + total_sks_gagal, 1)
    min_ips = ips_mat.min(axis=1)

    mk_matrix = np.column_stack(list(mk_data.values()))
    mk_mean = np.nanmean(mk_matrix, axis=1)
    mk_mean = np.where(np.isnan(mk_mean), 18.0 + 19.5 * mean_ips, mk_mean)

    risk_logit = (
        0.20
        - 0.14 * (total_sks_lulus - 75.0)
        + 0.18 * (total_sks_gagal - 6.0)
        - 2.60 * (mean_ips - 2.95)
        - 1.10 * (min_ips - 2.55)
        - 4.50 * (rasio_lulus - 0.89)
        - 0.04 * (mk_mean - 73.0)
        + rng.normal(0.0, 1.15, size=n_samples)
    )
    risk_prob = 1.0 / (1.0 + np.exp(-risk_logit))
    target_berisiko = rng.binomial(1, risk_prob).astype(int)

    # 7. Susun kolom sesuai schema persis template upload + target
    data = {
        "NPM": npms,
        "Nama": names,
        "SKS_LULUS_SMT_1": sks_lulus_cum[:, 0],
        "SKS_LULUS_SMT_2": sks_lulus_cum[:, 1],
        "SKS_LULUS_SMT_3": sks_lulus_cum[:, 2],
        "SKS_LULUS_SMT_4": sks_lulus_cum[:, 3],
        "SKS_TIDAK_LULUS_SMT_1": sks_gagal_cum[:, 0],
        "SKS_TIDAK_LULUS_SMT_2": sks_gagal_cum[:, 1],
        "SKS_TIDAK_LULUS_SMT_3": sks_gagal_cum[:, 2],
        "SKS_TIDAK_LULUS_SMT_4": sks_gagal_cum[:, 3],
        "IPS_SMT_1": ips_mat[:, 0],
        "IPS_SMT_2": ips_mat[:, 1],
        "IPS_SMT_3": ips_mat[:, 2],
        "IPS_SMT_4": ips_mat[:, 3],
    }
    data.update(mk_data)
    data["target_berisiko"] = target_berisiko

    return pd.DataFrame(data)


def print_summary(df: pd.DataFrame, output_path: Path) -> None:
    """Cetak ringkasan dataset sintetis untuk verifikasi cepat."""
    n_rows, n_cols = df.shape
    label_counts = df["target_berisiko"].value_counts().sort_index()
    risk_ratio = df["target_berisiko"].mean() * 100

    ips_cols = ["IPS_SMT_1", "IPS_SMT_2", "IPS_SMT_3", "IPS_SMT_4"]
    ips_mean_per_row = df[ips_cols].mean(axis=1)
    summary_by_label = (
        df.assign(IPS_RATA_RATA=ips_mean_per_row)
        .groupby("target_berisiko")[["IPS_RATA_RATA", "SKS_LULUS_SMT_4", "SKS_TIDAK_LULUS_SMT_4"]]
        .mean()
        .round(2)
    )
    mk_missing_pct = df[MK_COLUMNS].isna().mean().mean() * 100

    print("=== RINGKASAN DATA SINTETIS EWS ===")
    print(f"File output       : {output_path}")
    print(f"Jumlah baris/kolom: {n_rows} baris x {n_cols} kolom")
    print(
        f"Proporsi label    : 0 (Tepat Waktu) = {label_counts.get(0, 0)} "
        f"({100 - risk_ratio:.2f}%) | "
        f"1 (Berisiko) = {label_counts.get(1, 0)} ({risk_ratio:.2f}%)"
    )
    print(f"Missing nilai MK  : {mk_missing_pct:.2f}%")
    print("\nRata-rata per label (0=Tepat Waktu, 1=Berisiko):")
    print(summary_by_label.to_string())


def main() -> None:
    """Jalankan generator dan simpan dataset sintetis ke CSV."""
    df = generate_synthetic_students(
        n_samples=DEFAULT_N_SAMPLES,
        seed=DEFAULT_SEED,
    )
    DEFAULT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DEFAULT_OUTPUT_PATH, index=False)
    print_summary(df, DEFAULT_OUTPUT_PATH)


if __name__ == "__main__":
    main()
