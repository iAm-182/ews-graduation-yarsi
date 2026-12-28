"""Pipeline training, evaluasi LOAO, ekspor model, dan laporan EWS (Colab Master v2).

Secara default berjalan pada dataset sintetis publik (`data/raw/synthetic_students.csv`)
untuk kebutuhan reproducible research. Untuk menjalankan pada data privat secara lokal:
    pixi run python scripts/train_ews.py --input path/ke/data_privat.csv --dataset-label PRIVATE
"""

import argparse
from pathlib import Path
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_SEED = 42
DECISION_THRESHOLD = 0.35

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

FITUR_KHS_21 = [
    "sks_lulus_semester_1",
    "sks_lulus_semester_2",
    "sks_lulus_semester_3",
    "sks_lulus_semester_4",
    "sks_tidak_lulus_semester_1",
    "sks_tidak_lulus_semester_2",
    "sks_tidak_lulus_semester_3",
    "sks_tidak_lulus_semester_4",
    "ips_semester_1",
    "ips_semester_2",
    "ips_semester_3",
    "ips_semester_4",
    "total_sks_lulus_4_semester",
    "rasio_kelulusan_sks",
    "jumlah_semester_aktif",
    "indikasi_semester_antara_lintas_semester",
    "total_retake_mk",
    "ips_minimum_4_semester",
    "delta_ips_2",
    "delta_ips_3",
    "delta_ips_4",
]

FITUR_MK_18 = [f"{c}_ORD4" for c in MK_COLUMNS] + [
    "jml_mk_gagal_DE",
    "jml_mk_kurang_bawah_65",
    "jml_mk_baik_AB",
]

FITUR_ALL_39 = FITUR_KHS_21 + FITUR_MK_18


def engineer_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Bangun 21 fitur KHS + 18 fitur MK ordinal 4-level (total 39 fitur, tanpa IPK)."""
    df = df_raw.copy()

    # Ekstrak angkatan dari NPM (format TI YARSI: 140 + YYYY + 3 digit)
    if "angkatan" not in df.columns:
        df["angkatan"] = df["NPM"].astype(str).str[3:7].astype(int)

    # 1. SKS lulus per semester (selisih kumulatif)
    df["total_sks_lulus_4_semester"] = pd.to_numeric(
        df["SKS_LULUS_SMT_4"], errors="coerce"
    ).fillna(0)
    df["sks_lulus_semester_1"] = pd.to_numeric(
        df["SKS_LULUS_SMT_1"], errors="coerce"
    ).fillna(0)
    for s in [2, 3, 4]:
        df[f"sks_lulus_semester_{s}"] = (
            pd.to_numeric(df[f"SKS_LULUS_SMT_{s}"], errors="coerce")
            - pd.to_numeric(df[f"SKS_LULUS_SMT_{s - 1}"], errors="coerce")
        ).clip(lower=0).fillna(0)

    # 2. SKS tidak lulus per semester (selisih kumulatif)
    df["sks_tidak_lulus_semester_1"] = (
        pd.to_numeric(df["SKS_TIDAK_LULUS_SMT_1"], errors="coerce")
        .clip(lower=0)
        .fillna(0)
    )
    for s in [2, 3, 4]:
        df[f"sks_tidak_lulus_semester_{s}"] = (
            pd.to_numeric(df[f"SKS_TIDAK_LULUS_SMT_{s}"], errors="coerce")
            - pd.to_numeric(df[f"SKS_TIDAK_LULUS_SMT_{s - 1}"], errors="coerce")
        ).clip(lower=0).fillna(0)

    total_sks_gagal = df[[f"sks_tidak_lulus_semester_{s}" for s in [1, 2, 3, 4]]].sum(axis=1)
    total_sks_diambil = df["total_sks_lulus_4_semester"] + total_sks_gagal

    # 3. IPS, SKS diambil, dan status aktif tiap semester
    for s in [1, 2, 3, 4]:
        df[f"sks_diambil_semester_{s}"] = (
            df[f"sks_lulus_semester_{s}"] + df[f"sks_tidak_lulus_semester_{s}"]
        )
        df[f"ips_semester_{s}"] = pd.to_numeric(
            df[f"IPS_SMT_{s}"], errors="coerce"
        ).fillna(0.0)
        df[f"status_aktif_semester_{s}"] = (
            (df[f"sks_diambil_semester_{s}"] > 0) | (df[f"ips_semester_{s}"] > 0)
        ).astype(int)

    # 4. Fitur agregat & trajektori KHS (IPK sengaja tidak dipakai)
    df["jumlah_semester_aktif"] = df[
        [f"status_aktif_semester_{s}" for s in [1, 2, 3, 4]]
    ].sum(axis=1)
    df["rasio_kelulusan_sks"] = np.where(
        total_sks_diambil > 0,
        (df["total_sks_lulus_4_semester"] / total_sks_diambil).round(4),
        0.0,
    )
    df["indikasi_semester_antara_lintas_semester"] = (
        (df["sks_diambil_semester_2"] > 20) | (df["sks_diambil_semester_4"] > 24)
    ).astype(int)

    if "total_retake_mk" in df.columns:
        df["total_retake_mk"] = (
            pd.to_numeric(df["total_retake_mk"], errors="coerce").fillna(0).astype(int)
        )
    else:
        # Estimasi retake dari total SKS tidak lulus (asumsi ~3 SKS per MK)
        df["total_retake_mk"] = (total_sks_gagal // 3).astype(int)

    df["ips_minimum_4_semester"] = df[[f"ips_semester_{s}" for s in [1, 2, 3, 4]]].min(axis=1)
    df["delta_ips_2"] = (df["ips_semester_2"] - df["ips_semester_1"]).round(4)
    df["delta_ips_3"] = (df["ips_semester_3"] - df["ips_semester_2"]).round(4)
    df["delta_ips_4"] = (df["ips_semester_4"] - df["ips_semester_3"]).round(4)

    # 5. Konversi 15 MK ke ordinal 4-level + 3 rekap (Model 2)
    for col in MK_COLUMNS:
        s_val = pd.to_numeric(df[col], errors="coerce")
        df[f"{col}_ORD4"] = np.select(
            [s_val.isna(), s_val < 50.0, s_val < 65.0, s_val < 75.0, s_val >= 75.0],
            [0, 1, 2, 3, 4],
            default=0,
        )

    ord4_cols = [f"{col}_ORD4" for col in MK_COLUMNS]
    df["jml_mk_gagal_DE"] = (df[ord4_cols] == 1).sum(axis=1)
    df["jml_mk_kurang_bawah_65"] = df[ord4_cols].isin([1, 2]).sum(axis=1)
    df["jml_mk_baik_AB"] = (df[ord4_cols] >= 3).sum(axis=1)

    return df


def build_finalists(seed: int = RANDOM_SEED) -> dict:
    """Bangun 4 model finalis persis konfigurasi Colab Master v2 (tanpa SMOTE)."""
    rf_m = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "clf",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                class_weight="balanced",
                random_state=seed,
            ),
        ),
    ])
    et_m = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        (
            "clf",
            ExtraTreesClassifier(
                n_estimators=300,
                max_depth=6,
                class_weight="balanced",
                random_state=seed,
            ),
        ),
    ])
    svm_m = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        (
            "clf",
            SVC(
                C=1.5,
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=seed,
            ),
        ),
    ])
    stack_m = StackingClassifier(
        estimators=[("rf", rf_m), ("et", et_m), ("svm", svm_m)],
        final_estimator=LogisticRegression(
            C=1.0,
            class_weight="balanced",
            random_state=seed,
        ),
        cv=3,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    return {
        "1. Random Forest": rf_m,
        "2. ExtraTrees": et_m,
        "3. SVM-RBF": svm_m,
        "4. Stacking (RF+ET+SVM)": stack_m,
    }


def evaluate_loao(
    df: pd.DataFrame,
    threshold: float = DECISION_THRESHOLD,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, dict]:
    """Jalankan evaluasi Leave-One-Angkatan-Out (LOAO) untuk Model 1 (21) & Model 2 (39)."""
    y = df["target_berisiko"].values
    cohorts = sorted(df["angkatan"].unique())

    feature_sets = [
        ("A. Hanya KHS (21 Fitur)", FITUR_KHS_21),
        ("B. KHS + 15 MK Grade (39 Fitur)", FITUR_ALL_39),
    ]

    rows = []
    stack_oof_preds = {}

    for set_label, cols in feature_sets:
        X = df[cols].copy()
        for model_name in build_finalists(seed).keys():
            oof_probs = np.zeros(len(df), dtype=float)
            train_ms_list, pred_ms_list, n_test_list = [], [], []

            for test_yr in cohorts:
                tr_mask = (df["angkatan"] != test_yr).values
                te_mask = (df["angkatan"] == test_yr).values
                model = build_finalists(seed)[model_name]

                t0 = time.perf_counter()
                model.fit(X.iloc[tr_mask], y[tr_mask])
                train_ms_list.append((time.perf_counter() - t0) * 1000)

                t1 = time.perf_counter()
                oof_probs[te_mask] = model.predict_proba(X.iloc[te_mask])[:, 1]
                pred_ms_list.append((time.perf_counter() - t1) * 1000)
                n_test_list.append(int(te_mask.sum()))

            preds = (oof_probs >= threshold).astype(int)
            if "Stacking" in model_name:
                stack_oof_preds[set_label] = preds

            tn, fp, fn, tp = confusion_matrix(y, preds).ravel()
            avg_pred_ms = float(np.mean(pred_ms_list))
            ms_per_student = avg_pred_ms / float(np.mean(n_test_list))

            rows.append({
                "Set Fitur": set_label,
                "Model": model_name,
                "Accuracy (%)": round(accuracy_score(y, preds) * 100, 2),
                "Recall (%)": round(recall_score(y, preds) * 100, 2),
                "Precision (%)": round(precision_score(y, preds) * 100, 2),
                "F2 (%)": round(fbeta_score(y, preds, beta=2) * 100, 2),
                "ROC-AUC (%)": round(roc_auc_score(y, oof_probs) * 100, 2),
                "FN": int(fn),
                "FP": int(fp),
                "Train (ms)": round(float(np.mean(train_ms_list)), 1),
                "Pred/Mhs (ms)": round(ms_per_student, 3),
            })

    df_metrics = (
        pd.DataFrame(rows)
        .sort_values(["Set Fitur", "F2 (%)"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return df_metrics, stack_oof_preds


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    stack_oof_preds: dict,
    dataset_label: str,
    output_path: Path,
) -> None:
    """Simpan plot Confusion Matrix untuk Stacking Model 1 & Model 2."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = ["Aman (0)", "Berisiko (1)"]

    for ax, (title, y_pred) in zip(axes, stack_oof_preds.items()):
        cm = confusion_matrix(y_true, y_pred)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{title}\n(Thr={DECISION_THRESHOLD})", fontsize=10)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12)

    fig.suptitle(
        f"LOAO Confusion Matrix — Stacking v2 [{dataset_label} DATA]",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def export_final_models(
    df: pd.DataFrame,
    dataset_label: str,
    models_dir: Path,
    threshold: float = DECISION_THRESHOLD,
    seed: int = RANDOM_SEED,
) -> list[dict]:
    """Latih ulang Stacking pada seluruh data dan ekspor paket `.joblib`."""
    models_dir.mkdir(parents=True, exist_ok=True)
    y = df["target_berisiko"].values
    exported = []

    configs = [
        (
            "model_ews_stacking_khs_v2.joblib",
            FITUR_KHS_21,
            "Stacking (RF+ET+SVM) — Hanya KHS 21 Fitur",
        ),
        (
            "model_ews_stacking_mk_grade_v2.joblib",
            FITUR_ALL_39,
            "Stacking (RF+ET+SVM) — KHS + 15 MK Grade 39 Fitur",
        ),
    ]

    for fname, cols, label in configs:
        model = build_finalists(seed)["4. Stacking (RF+ET+SVM)"]
        t0 = time.perf_counter()
        model.fit(df[cols], y)
        train_ms = (time.perf_counter() - t0) * 1000

        t1 = time.perf_counter()
        _ = model.predict_proba(df[cols])[:, 1]
        pred_ms = (time.perf_counter() - t1) * 1000

        pkg = {
            "label": label,
            "dataset_type": dataset_label,
            "model": model,
            "features": cols,
            "threshold": threshold,
            "train_ms": round(train_ms, 1),
            "pred_ms_total": round(pred_ms, 2),
            "pred_ms_per_mhs": round(pred_ms / len(df), 3),
        }
        out_file = models_dir / fname
        joblib.dump(pkg, out_file)
        exported.append({
            "file": str(out_file),
            "train_ms": pkg["train_ms"],
            "pred_ms_per_mhs": pkg["pred_ms_per_mhs"],
        })

    return exported


def write_markdown_report(
    df_metrics: pd.DataFrame,
    exported: list[dict],
    input_path: Path,
    dataset_label: str,
    n_rows: int,
    report_path: Path,
) -> None:
    """Tulis laporan ringkas Markdown secara transparan (SYNTHETIC vs PRIVATE)."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    header_table = "| " + " | ".join(df_metrics.columns) + " |"
    sep_table = "| " + " | ".join(["---"] * len(df_metrics.columns)) + " |"
    body_rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df_metrics.values
    ]
    md_table = "\n".join([header_table, sep_table, *body_rows])

    note = (
        "> **Catatan Transparansi:** Hasil di bawah berasal dari **DATA SINTETIS** "
        "untuk verifikasi reproducibility pipeline publik, bukan metrik data privat mahasiswa YARSI."
        if dataset_label.upper() == "SYNTHETIC"
        else "> **Catatan:** Hasil di bawah berasal dari eksekusi lokal pada **DATA PRIVAT**."
    )

    lines = [
        f"# Laporan Evaluasi LOAO — EWS Kelulusan TI YARSI ({dataset_label})",
        "",
        note,
        "",
        f"- **Dataset:** `{input_path}` (`N = {n_rows}`)",
        f"- **Konfigurasi:** Colab Master v2 (tanpa SMOTE, tanpa Platt calibration, threshold `{DECISION_THRESHOLD}` recall-first, `seed={RANDOM_SEED}`)",
        "",
        "## Hasil Evaluasi Leave-One-Angkatan-Out (LOAO)",
        "",
        md_table,
        "",
        "## Model Tersimpan (`.joblib`)",
        "",
        *[
            f"- `{item['file']}` (Train: `{item['train_ms']} ms`, Pred: `{item['pred_ms_per_mhs']} ms/mhs`)"
            for item in exported
        ],
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    """Parse argumen CLI agar pipeline mendukung data sintetis default maupun privat."""
    parser = argparse.ArgumentParser(
        description="Training & Evaluasi LOAO Pipeline EWS Kelulusan TI YARSI (Colab Master v2)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/synthetic_students.csv"),
        help="Path file CSV input (default: data/raw/synthetic_students.csv).",
    )
    parser.add_argument(
        "--dataset-label",
        type=str,
        default="SYNTHETIC",
        help="Label sumber data pada laporan (SYNTHETIC atau PRIVATE).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Folder output model .joblib (default: models).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("reports"),
        help="Folder output laporan evaluasi (default: reports).",
    )
    return parser.parse_args()


def main() -> None:
    """Jalankan seluruh alur: load -> feature engineering -> LOAO -> export -> report."""
    args = parse_args()
    df_raw = pd.read_csv(args.input)
    df_feat = engineer_features(df_raw)

    print(f"=== EWS TRAINING PIPELINE (Colab Master v2 | {args.dataset_label}) ===")
    print(f"Input   : {args.input} (N={len(df_feat)}, Angkatan={sorted(df_feat['angkatan'].unique().tolist())})")
    print(f"Setting : Threshold={DECISION_THRESHOLD} (Recall-First), Seed={RANDOM_SEED}, Tanpa SMOTE\n")

    df_metrics, stack_oof_preds = evaluate_loao(df_feat, DECISION_THRESHOLD, RANDOM_SEED)
    print(df_metrics.to_string(index=False))

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_csv = args.reports_dir / "loao_metrics.csv"
    df_metrics.to_csv(metrics_csv, index=False)

    cm_plot = args.reports_dir / "confusion_matrix_stacking.png"
    save_confusion_matrix_plot(
        df_feat["target_berisiko"].values,
        stack_oof_preds,
        args.dataset_label,
        cm_plot,
    )

    exported = export_final_models(
        df_feat,
        args.dataset_label,
        args.models_dir,
        DECISION_THRESHOLD,
        RANDOM_SEED,
    )

    report_md = args.reports_dir / "loao_summary.md"
    write_markdown_report(
        df_metrics,
        exported,
        args.input,
        args.dataset_label,
        len(df_feat),
        report_md,
    )

    print("\n=== OUTPUT TERSIMPAN ===")
    print(f"- Metrik CSV : {metrics_csv}")
    print(f"- Laporan MD : {report_md}")
    print(f"- Plot CM    : {cm_plot}")
    for item in exported:
        print(f"- Model      : {item['file']} (Train {item['train_ms']} ms | Pred {item['pred_ms_per_mhs']} ms/mhs)")


if __name__ == "__main__":
    main()
