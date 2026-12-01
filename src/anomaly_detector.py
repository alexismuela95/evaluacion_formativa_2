"""Unsupervised anomaly detection using Local Outlier Factor and Isolation Forest."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor


@dataclass(frozen=True)
class AnomalyResult:
    """Stores detection metrics against known synthetic outliers."""

    method: str
    detected_count: int
    precision: float
    recall: float


def generate_synthetic_telemetry(
    n_inliers: int = 200,
    n_outliers: int = 20,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 2D normal inliers and uniform outliers (1 = anomaly, 0 = normal)."""
    rng = np.random.default_rng(random_state)
    inliers = 0.3 * rng.standard_normal((n_inliers, 2))
    x_inliers = np.vstack([inliers + 2.0, inliers - 2.0])
    x_outliers = rng.uniform(low=-4.5, high=4.5, size=(n_outliers, 2))
    x = np.vstack([x_inliers, x_outliers])
    y_true = np.array([0] * len(x_inliers) + [1] * len(x_outliers))
    return x, y_true


def evaluate_anomaly_detectors(
    x: np.ndarray,
    y_true: np.ndarray,
    contamination: float = 0.05,
    n_neighbors: int = 20,
    random_state: int = 42,
) -> list[AnomalyResult]:
    """Run LocalOutlierFactor and IsolationForest and score against ground truth."""
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
    lof_pred = (lof.fit_predict(x) == -1).astype(int)

    iso = IsolationForest(contamination=contamination, random_state=random_state)
    iso_pred = (iso.fit_predict(x) == -1).astype(int)

    results: list[AnomalyResult] = []
    for name, pred in [("LocalOutlierFactor", lof_pred), ("IsolationForest", iso_pred)]:
        results.append(
            AnomalyResult(
                method=name,
                detected_count=int(pred.sum()),
                precision=float(precision_score(y_true, pred, zero_division=0)),
                recall=float(recall_score(y_true, pred, zero_division=0)),
            )
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Anomaly detection benchmark (LOF vs Isolation Forest).")
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--contamination", type=float, default=0.05)
    args = parser.parse_args()

    x, y_true = generate_synthetic_telemetry()
    results = evaluate_anomaly_detectors(
        x, y_true, contamination=args.contamination, n_neighbors=args.neighbors
    )
    print(f"Samples: {len(x)} | Ground-truth anomalies: {int(y_true.sum())}")
    for res in results:
        print(
            f"- {res.method}: detected={res.detected_count} | "
            f"precision={res.precision:.4f} | recall={res.recall:.4f}"
        )


if __name__ == "__main__":
    main()
