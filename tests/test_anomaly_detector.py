"""Unit tests for LOF and Isolation Forest anomaly detection."""

from src.anomaly_detector import evaluate_anomaly_detectors, generate_synthetic_telemetry


def test_anomaly_detectors_identify_outliers() -> None:
    x, y_true = generate_synthetic_telemetry(n_inliers=150, n_outliers=20, random_state=42)
    results = evaluate_anomaly_detectors(x, y_true, contamination=0.06, n_neighbors=20)
    assert len(results) == 2
    for res in results:
        assert res.detected_count > 0
        assert res.precision >= 0.50
        assert res.recall >= 0.50
