"""Evaluate music genre classification baselines across multiple leakage-free protocols.

Protocols evaluated:
1. Step 2 Official Split (10 train / 4 test tracks) — basic 4 features vs full 28 features.
2. Leave-One-Out CV on all 14 tracks (5 genres) and on the 13 multi-sample tracks (4 genres).
3. Leakage-free 3-second segment split (100 train / 40 test segments, strictly grouped by
   the Step 2 track split), with both segment-level and track-level majority-vote metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

from baselines import (
    GaussianNBBaseline,
    KNNBaseline,
    MajorityClassBaseline,
    NearestCentroidBaseline,
    StandardScaler,
    compute_metrics,
)
from extract_features import BASIC_FEATURE_NAMES, FULL_FEATURE_NAMES

ALL_GENRES = ["blues", "classical", "hiphop", "jazz", "rock"]
MULTI_SAMPLE_GENRES = ["blues", "classical", "hiphop", "rock"]


def load_feature_csv(
    csv_path: Path, feature_names: list[str]
) -> tuple[list[dict[str, str]], np.ndarray, list[str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    X = np.array(
        [[float(row[col]) for col in feature_names] for row in rows],
        dtype=np.float64,
    )
    y = [row["genre"] for row in rows]
    return rows, X, y


def _time_inference_ms(model, X_test: np.ndarray, repeats: int = 50) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(X_test)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return round(elapsed_ms / (repeats * max(len(X_test), 1)), 4)


def evaluate_holdout(
    rows: list[dict[str, str]],
    X: np.ndarray,
    y: list[str],
    model_factories: dict[str, Callable[[], object]],
    eval_labels: list[str],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]

    X_train, y_train = X[train_idx], [y[i] for i in train_idx]
    X_test, y_test = X[test_idx], [y[i] for i in test_idx]
    test_rows = [rows[i] for i in test_idx]

    results: dict[str, dict[str, object]] = {}
    pred_records: list[dict[str, object]] = []

    for key, factory in model_factories.items():
        model = factory()
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)
        infer_ms = _time_inference_ms(model, X_test)

        metrics = compute_metrics(y_test, preds, labels=eval_labels)
        entry = metrics.to_dict()
        entry["model_name"] = getattr(model, "name", key)
        entry["fit_ms"] = fit_ms
        entry["inference_ms_per_sample"] = infer_ms
        results[key] = entry

        for row, yt, yp, prob_vec in zip(test_rows, y_test, preds, probs):
            confidence = float(np.max(prob_vec))
            pred_records.append(
                {
                    "model_key": key,
                    "model_name": entry["model_name"],
                    "item_id": row.get("segment_id", row["file_name"]),
                    "file_name": row["file_name"],
                    "true_genre": yt,
                    "predicted_genre": yp,
                    "correct": int(yt == yp),
                    "confidence": round(confidence, 4),
                }
            )

    return results, pred_records


def evaluate_loocv(
    rows: list[dict[str, str]],
    X: np.ndarray,
    y: list[str],
    model_factories: dict[str, Callable[[], object]],
    eval_labels: list[str],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    n = len(rows)
    results: dict[str, dict[str, object]] = {}
    pred_records: list[dict[str, object]] = []

    for key, factory in model_factories.items():
        y_pred: list[str] = []
        confidences: list[float] = []
        model_name = key
        t0 = time.perf_counter()

        for i in range(n):
            train_mask = [j for j in range(n) if j != i]
            X_train = X[train_mask]
            y_train = [y[j] for j in train_mask]
            X_val = X[i : i + 1]

            model = factory()
            model_name = getattr(model, "name", key)
            model.fit(X_train, y_train)
            pred = model.predict(X_val)[0]
            prob = float(np.max(model.predict_proba(X_val)[0]))
            y_pred.append(pred)
            confidences.append(prob)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        metrics = compute_metrics(y, y_pred, labels=eval_labels)
        entry = metrics.to_dict()
        entry["model_name"] = model_name
        entry["total_cv_ms"] = total_ms
        results[key] = entry

        for row, yt, yp, conf in zip(rows, y, y_pred, confidences):
            pred_records.append(
                {
                    "model_key": key,
                    "model_name": model_name,
                    "file_name": row["file_name"],
                    "true_genre": yt,
                    "predicted_genre": yp,
                    "correct": int(yt == yp),
                    "confidence": round(conf, 4),
                }
            )

    return results, pred_records


def aggregate_segment_predictions(
    seg_pred_records: list[dict[str, object]],
    eval_labels: list[str],
) -> dict[str, dict[str, object]]:
    """Aggregate 3-second segment predictions to track level via majority voting."""
    grouped: dict[str, dict[str, list[dict[str, object]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    model_names: dict[str, str] = {}
    for rec in seg_pred_records:
        mk = str(rec["model_key"])
        model_names[mk] = str(rec["model_name"])
        grouped[mk][str(rec["file_name"])].append(rec)

    aggregated: dict[str, dict[str, object]] = {}
    for mk, tracks in grouped.items():
        y_true: list[str] = []
        y_pred: list[str] = []
        track_details: list[dict[str, object]] = []

        for file_name in sorted(tracks.keys()):
            recs = tracks[file_name]
            true_genre = str(recs[0]["true_genre"])
            votes = Counter(str(r["predicted_genre"]) for r in recs)
            # Break ties by sum of confidence, then alphabetical order
            conf_by_genre: dict[str, float] = defaultdict(float)
            for r in recs:
                conf_by_genre[str(r["predicted_genre"])] += float(r["confidence"])
            winner = sorted(
                votes.keys(),
                key=lambda g: (-votes[g], -conf_by_genre[g], g),
            )[0]
            y_true.append(true_genre)
            y_pred.append(winner)
            track_details.append(
                {
                    "file_name": file_name,
                    "true_genre": true_genre,
                    "predicted_genre": winner,
                    "correct": int(true_genre == winner),
                    "segment_votes": dict(sorted(votes.items())),
                }
            )

        metrics = compute_metrics(y_true, y_pred, labels=eval_labels)
        entry = metrics.to_dict()
        entry["model_name"] = model_names[mk]
        entry["track_votes"] = track_details
        aggregated[mk] = entry

    return aggregated


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_plots(
    results: dict[str, object],
    rows_30s: list[dict[str, str]],
    X_30s: np.ndarray,
    plots_dir: Path,
) -> list[str]:
    """Generate clean, high-DPI evaluation figures with matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot generation.")
        return []

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 10,
        }
    )

    # 1. Baseline comparison across LOOCV (14 tracks) and 3-second segments (40 clips)
    loocv_res = results["protocols"]["loocv_14_tracks_full28"]["models"]
    seg_res = results["protocols"]["segments_3s_40_test_full28"]["models"]

    common_keys = [
        ("majority", "Majority\n(ZeroR)"),
        ("nearest_centroid", "Nearest\nCentroid"),
        ("knn_1", "1-NN"),
        ("gaussian_nb", "Gaussian\nNB"),
    ]
    labels = [lbl for _, lbl in common_keys]
    loocv_acc = [loocv_res[k]["accuracy"] * 100 for k, _ in common_keys]
    loocv_f1 = [loocv_res[k]["macro_f1"] * 100 for k, _ in common_keys]
    seg_acc = [seg_res[k]["accuracy"] * 100 for k, _ in common_keys]
    seg_f1 = [seg_res[k]["macro_f1"] * 100 for k, _ in common_keys]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    x = np.arange(len(labels))
    width = 0.34

    for ax, acc, f1, title in [
        (axes[0], loocv_acc, loocv_f1, "14-Track LOOCV (5 Genres)"),
        (axes[1], seg_acc, seg_f1, "3s Segment Split (100 Train / 40 Test)"),
    ]:
        b1 = ax.bar(x - width / 2, acc, width, label="Accuracy (%)", color="#2563eb")
        b2 = ax.bar(x + width / 2, f1, width, label="Macro-F1 (%)", color="#f59e0b")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 112)
        ax.set_axisbelow(True)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
    axes[0].set_ylabel("Score (%)")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.96),
    )
    fig.suptitle(
        "Step 4 Baseline Model Comparison (28 Acoustic Features)",
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    p1 = plots_dir / "baseline_comparison.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    # Helper for confusion matrix heatmap
    def _plot_cm(cm_data: list[list[int]], cls_labels: list[str], title: str, out_path: Path) -> None:
        cm = np.asarray(cm_data, dtype=int)
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks(np.arange(len(cls_labels)))
        ax.set_yticks(np.arange(len(cls_labels)))
        ax.set_xticklabels(cls_labels, rotation=30, ha="right")
        ax.set_yticklabels(cls_labels)
        ax.set_xlabel("Predicted Genre")
        ax.set_ylabel("True Genre")
        ax.set_title(title, fontweight="bold", pad=10)
        ax.grid(False)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j,
                    i,
                    str(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "#111827",
                    fontweight="bold",
                )
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    # 2. Best baseline confusion matrix on 14-track LOOCV
    best_loocv_key = results["summary"]["best_loocv_model_key"]
    best_loocv = loocv_res[best_loocv_key]
    p2 = plots_dir / "confusion_matrix_loocv.png"
    _plot_cm(
        best_loocv["confusion_matrix"],
        best_loocv["labels"],
        f"LOOCV Confusion Matrix — {best_loocv['model_name']}\n"
        f"(Acc={best_loocv['accuracy']*100:.1f}%, Macro-F1={best_loocv['macro_f1']*100:.1f}%)",
        p2,
    )
    saved.append(p2.name)

    # 3. Best baseline confusion matrix on 40 test 3-second segments
    best_seg_key = results["summary"]["best_3s_segment_model_key"]
    best_seg = seg_res[best_seg_key]
    p3 = plots_dir / "confusion_matrix_3s.png"
    _plot_cm(
        best_seg["confusion_matrix"],
        best_seg["labels"],
        f"3s Segment Test Confusion Matrix — {best_seg['model_name']}\n"
        f"(Acc={best_seg['accuracy']*100:.1f}%, Macro-F1={best_seg['macro_f1']*100:.1f}%)",
        p3,
    )
    saved.append(p3.name)

    # 4. Standardized acoustic feature profile heatmap per genre (key interpretable features)
    profile_cols = [
        "zcr_mean",
        "rms_mean",
        "spectral_centroid_mean",
        "spectral_bandwidth_mean",
        "spectral_rolloff_mean",
        "spectral_flatness_mean",
        "low_band_ratio_mean",
        "mid_band_ratio_mean",
        "high_band_ratio_mean",
        "mfcc_1_mean",
        "mfcc_2_mean",
        "mfcc_3_mean",
    ]
    pretty_cols = [
        "ZCR",
        "RMS",
        "Centroid",
        "Bandwidth",
        "Rolloff 85%",
        "Flatness",
        "Low Band",
        "Mid Band",
        "High Band",
        "MFCC-1",
        "MFCC-2",
        "MFCC-3",
    ]
    col_indices = [FULL_FEATURE_NAMES.index(c) for c in profile_cols]
    X_sub = StandardScaler().fit_transform(X_30s[:, col_indices])
    genres_arr = np.asarray([r["genre"] for r in rows_30s])

    mat = np.vstack([X_sub[genres_arr == g].mean(axis=0) for g in ALL_GENRES])
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-1.8, vmax=1.8)
    fig.colorbar(im, ax=ax, label="Mean Z-Score")
    ax.set_xticks(np.arange(len(pretty_cols)))
    ax.set_yticks(np.arange(len(ALL_GENRES)))
    ax.set_xticklabels(pretty_cols, rotation=30, ha="right")
    ax.set_yticklabels(ALL_GENRES)
    ax.set_title("Standardized Acoustic Feature Profile by Genre (14 Tracks)", fontweight="bold", pad=10)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(val) > 1.05 else "#111827",
            )
    fig.tight_layout()
    p4 = plots_dir / "feature_profiles.png"
    fig.savefig(p4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4.name)

    return saved


def run_all(repo_root: Path) -> dict[str, object]:
    processed = repo_root / "data" / "processed"
    reports = repo_root / "reports"
    plots_dir = reports / "plots"

    f30_path = processed / "features_30s.csv"
    f3_path = processed / "features_3s.csv"

    rows_30s_basic, X_30s_basic, y_30s = load_feature_csv(f30_path, BASIC_FEATURE_NAMES)
    rows_30s_full, X_30s_full, _ = load_feature_csv(f30_path, FULL_FEATURE_NAMES)
    rows_3s_full, X_3s_full, y_3s = load_feature_csv(f3_path, FULL_FEATURE_NAMES)

    track_models: dict[str, Callable[[], object]] = {
        "majority": MajorityClassBaseline,
        "nearest_centroid": NearestCentroidBaseline,
        "knn_1": lambda: KNNBaseline(k=1, name="1-NN (Euclidean)"),
        "knn_3": lambda: KNNBaseline(k=3, name="3-NN (Euclidean)"),
        "gaussian_nb": GaussianNBBaseline,
    }

    segment_models: dict[str, Callable[[], object]] = {
        "majority": MajorityClassBaseline,
        "nearest_centroid": NearestCentroidBaseline,
        "knn_1": lambda: KNNBaseline(k=1, name="1-NN (Euclidean)"),
        "knn_5": lambda: KNNBaseline(k=5, name="5-NN (Euclidean)"),
        "gaussian_nb": GaussianNBBaseline,
    }

    # Protocol A1: Step 2 Official Split (4 basic features)
    res_a1, _ = evaluate_holdout(
        rows_30s_basic, X_30s_basic, y_30s, track_models, eval_labels=MULTI_SAMPLE_GENRES
    )

    # Protocol A2: Step 2 Official Split (28 full acoustic features)
    res_a2, preds_step2 = evaluate_holdout(
        rows_30s_full, X_30s_full, y_30s, track_models, eval_labels=MULTI_SAMPLE_GENRES
    )

    # Protocol B1: 14-track LOOCV (all 5 genres)
    res_b1, preds_loocv = evaluate_loocv(
        rows_30s_full, X_30s_full, y_30s, track_models, eval_labels=ALL_GENRES
    )

    # Protocol B2: 13-track LOOCV (excluding singleton jazz)
    non_jazz_idx = [i for i, g in enumerate(y_30s) if g != "jazz"]
    rows_13 = [rows_30s_full[i] for i in non_jazz_idx]
    X_13 = X_30s_full[non_jazz_idx]
    y_13 = [y_30s[i] for i in non_jazz_idx]
    res_b2, _ = evaluate_loocv(
        rows_13, X_13, y_13, track_models, eval_labels=MULTI_SAMPLE_GENRES
    )

    # Protocol C: Leakage-free 3-second segment split (100 train / 40 test)
    res_c, preds_3s = evaluate_holdout(
        rows_3s_full, X_3s_full, y_3s, segment_models, eval_labels=MULTI_SAMPLE_GENRES
    )
    res_c_track_vote = aggregate_segment_predictions(preds_3s, eval_labels=MULTI_SAMPLE_GENRES)

    # Identify best non-dummy models by Macro-F1 (tie-break by Accuracy)
    def _best_key(model_dict: dict[str, dict[str, object]]) -> str:
        candidates = [k for k in model_dict if k != "majority"]
        return max(
            candidates,
            key=lambda k: (model_dict[k]["macro_f1"], model_dict[k]["accuracy"]),
        )

    best_step2_key = _best_key(res_a2)
    best_loocv_key = _best_key(res_b1)
    best_seg_key = _best_key(res_c)

    output: dict[str, object] = {
        "dataset": {
            "name": "GTZAN Genre Collection (Group Subset)",
            "total_tracks": len(rows_30s_full),
            "genres": ALL_GENRES,
            "genre_counts": dict(sorted(Counter(y_30s).items())),
            "step2_train_tracks": sum(1 for r in rows_30s_full if r["split"] == "train"),
            "step2_test_tracks": sum(1 for r in rows_30s_full if r["split"] == "test"),
            "total_3s_segments": len(rows_3s_full),
            "train_3s_segments": sum(1 for r in rows_3s_full if r["split"] == "train"),
            "test_3s_segments": sum(1 for r in rows_3s_full if r["split"] == "test"),
            "basic_feature_count": len(BASIC_FEATURE_NAMES),
            "full_feature_count": len(FULL_FEATURE_NAMES),
        },
        "primary_metric": "macro_f1",
        "secondary_metrics": ["accuracy", "macro_precision", "macro_recall", "inference_ms_per_sample"],
        "summary": {
            "best_step2_split_model_key": best_step2_key,
            "best_step2_split_macro_f1": res_a2[best_step2_key]["macro_f1"],
            "best_step2_split_accuracy": res_a2[best_step2_key]["accuracy"],
            "best_loocv_model_key": best_loocv_key,
            "best_loocv_macro_f1": res_b1[best_loocv_key]["macro_f1"],
            "best_loocv_accuracy": res_b1[best_loocv_key]["accuracy"],
            "best_3s_segment_model_key": best_seg_key,
            "best_3s_segment_macro_f1": res_c[best_seg_key]["macro_f1"],
            "best_3s_segment_accuracy": res_c[best_seg_key]["accuracy"],
        },
        "protocols": {
            "step2_split_basic4": {
                "description": "Step 2 official split (10 train / 4 test tracks) using 4 basic features",
                "models": res_a1,
            },
            "step2_split_full28": {
                "description": "Step 2 official split (10 train / 4 test tracks) using 28 acoustic features",
                "models": res_a2,
            },
            "loocv_14_tracks_full28": {
                "description": "Leave-One-Out CV across all 14 tracks (5 genres, jazz is singleton)",
                "models": res_b1,
            },
            "loocv_13_tracks_no_jazz_full28": {
                "description": "Leave-One-Out CV across 13 multi-sample tracks (4 genres excluding singleton jazz)",
                "models": res_b2,
            },
            "segments_3s_40_test_full28": {
                "description": "Leakage-free 3-second segment split (100 train / 40 test clips, grouped by Step 2 track split)",
                "models": res_c,
                "track_majority_vote": res_c_track_vote,
            },
        },
    }

    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "baseline_results.json").open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    write_csv(reports / "predictions_step2_split.csv", preds_step2)
    write_csv(reports / "predictions_loocv.csv", preds_loocv)
    write_csv(reports / "predictions_3s_segments.csv", preds_3s)

    plot_files = generate_plots(output, rows_30s_full, X_30s_full, plots_dir)
    output["plots"] = plot_files
    return output


def print_console_summary(output: dict[str, object]) -> None:
    print("=== Step 4 Baseline Evaluation Summary ===")
    ds = output["dataset"]
    print(
        f"Dataset: {ds['total_tracks']} tracks ({ds['step2_train_tracks']} train / {ds['step2_test_tracks']} test), "
        f"{ds['total_3s_segments']} 3s segments ({ds['train_3s_segments']} train / {ds['test_3s_segments']} test)"
    )
    for proto_key, proto_data in output["protocols"].items():
        print(f"\n--- {proto_key}: {proto_data['description']} ---")
        print(f"{'Model':<26} {'Acc':>8} {'Macro-F1':>10} {'Correct':>10}")
        for mk, m in proto_data["models"].items():
            print(
                f"{m['model_name']:<26} {m['accuracy']*100:>7.2f}% {m['macro_f1']*100:>9.2f}% "
                f"{m['correct']:>4}/{m['total']:<4}"
            )
        if "track_majority_vote" in proto_data:
            print("  [Track-level Majority Vote on 4 test tracks]")
            for mk, m in proto_data["track_majority_vote"].items():
                print(
                    f"  {m['model_name']:<24} {m['accuracy']*100:>7.2f}% {m['macro_f1']*100:>9.2f}% "
                    f"{m['correct']:>4}/{m['total']:<4}"
                )


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run Step 4 baseline evaluation pipeline.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=repo_root,
        help="Repository root directory",
    )
    args = parser.parse_args()
    output = run_all(args.repo_root)
    print_console_summary(output)
    print(f"\nSaved JSON report -> {args.repo_root / 'reports' / 'baseline_results.json'}")
    if output.get("plots"):
        print("Generated plots:", ", ".join(output["plots"]))


if __name__ == "__main__":
    main()
