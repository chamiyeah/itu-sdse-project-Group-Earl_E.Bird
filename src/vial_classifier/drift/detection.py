#Drift detection over logged inference requests (from notebook 02, cell 19).

#Two-sample KS tests compare the logged confidences and predicted classes with
#the baseline statistics written during training (drift_baseline_stats.json).

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

DEFAULT_DAYS = 7
KS_PVALUE_THRESHOLD = 0.05
MEAN_DIFF_THRESHOLD = 0.1
# Seed of the random baseline samples: the same log always gives the same answer
BASELINE_SEED = 42


def append_inference_log(log_path, entry):
#Append one entry to the JSON list in log_path. A failure never breaks inference :D
    log_path = Path(log_path)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logs = load_inference_logs(log_path)
        logs.append(entry)
        log_path.write_text(json.dumps(logs, indent=2))
    except Exception as e:
        print(f"Warning: Failed to log request: {e}")


def load_inference_logs(log_path):
    #Load the inference log JSON file (may not exist yet).
    if not Path(log_path).exists():
        return []
    try:
        with open(log_path, "r") as f:
            logs = json.load(f)
            if not isinstance(logs, list):
                return []
            return logs
    except Exception as e:
        print(f"Warning: Failed to load inference log: {e}")
        return []


def filter_logs_by_time(logs, days=DEFAULT_DAYS, now=None):
    #Only keep log entries from the last N days. Entries with an unreadable timestamp are kept
    if not logs:
        return []
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    filtered = []
    for log in logs:
        try:
            timestamp_str = log.get("timestamp", "")
            if timestamp_str:
                timestamp = datetime.fromisoformat(timestamp_str)
                if timestamp >= cutoff:
                    filtered.append(log)
        except (ValueError, TypeError):
            filtered.append(log)
    return filtered


def calculate_confidence_metrics(confidences):
    confidences_array = np.array(confidences)
    if len(confidences_array) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(confidences_array)),
        "std": float(np.std(confidences_array)),
        "min": float(np.min(confidences_array)),
        "max": float(np.max(confidences_array)),
    }


def _no_test_result(threshold):
    return {"ks_statistic": 0.0, "ks_pvalue": 1.0, "drift_detected": False, "threshold_ks": threshold}


def check_confidence_drift(current_confidences, baseline_stats, threshold=KS_PVALUE_THRESHOLD, rng=None):
    """KS test of the current confidence scores against the baseline.

    The baseline keeps only mean and std, so baseline samples are drawn from a
    normal distribution with those values. rng defaults to a generator with
    a fixed seed (the notebook uses the global np.random).
    """
    if not baseline_stats or "confidence_statistics" not in baseline_stats:
        return _no_test_result(threshold)

    current = np.array(current_confidences, dtype=float)
    if len(current) < 2:
        return _no_test_result(threshold)

    rng = rng if rng is not None else np.random.default_rng(BASELINE_SEED)
    baseline = baseline_stats["confidence_statistics"]
    baseline_mean = baseline["mean"]
    baseline_std = baseline["std"]
    current_mean = float(np.mean(current))

    baseline_samples = rng.normal(baseline_mean, baseline_std, size=len(current))
    ks_statistic, ks_pvalue = ks_2samp(baseline_samples, current)

    mean_diff = abs(current_mean - baseline_mean)
    drift_detected = bool(ks_pvalue < threshold or mean_diff > MEAN_DIFF_THRESHOLD)

    return {
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "mean_diff": float(mean_diff),
        "current_mean": current_mean,
        "baseline_mean": baseline_mean,
        "drift_detected": drift_detected,
        "threshold_ks": threshold,
        "threshold_mean": MEAN_DIFF_THRESHOLD,
    }


def check_class_distribution_drift(predictions, baseline_stats, threshold=KS_PVALUE_THRESHOLD, rng=None):
    # KS test of the predicted classes against the classes predicted on the validation set.
    # The notebook uses class_distribution, which counts the true labels: the model's own
    # errors would then look like drift.
    if not baseline_stats or "prediction_distribution" not in baseline_stats:
        return _no_test_result(threshold)

    if len(predictions) == 0:
        return _no_test_result(threshold)

    rng = rng if rng is not None else np.random.default_rng(BASELINE_SEED)
    baseline = baseline_stats["prediction_distribution"]
    baseline_total = baseline["total"]
    baseline_dist = np.array([
        baseline["pred_0_count"] / baseline_total,
        baseline["pred_1_count"] / baseline_total,
    ])

    baseline_samples = rng.choice([0, 1], size=baseline_total, p=baseline_dist)
    ks_statistic, ks_pvalue = ks_2samp(baseline_samples, predictions)

    return {
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "drift_detected": bool(ks_pvalue < threshold),
        "threshold_ks": threshold,
    }


def detect_drift(logs, days=DEFAULT_DAYS, baseline_stats=None, threshold=KS_PVALUE_THRESHOLD, rng=None, now=None):
    # Main drift detection: confidences + class distribution of the last N days of logs
    filtered_logs = filter_logs_by_time(logs, days=days, now=now)

    if not filtered_logs:
        return {
            "overall_drift_detected": False,
            "num_samples": 0,
            "confidence_drift": None,
            "class_distribution_drift": None,
            "error": "No logs found",
        }

    confidences = [float(log["confidence"]) for log in filtered_logs if log.get("confidence") is not None]
    predictions = [int(log["prediction"]) for log in filtered_logs if log.get("prediction") is not None]

    confidence_results = check_confidence_drift(confidences, baseline_stats or {}, threshold, rng)
    class_dist_results = check_class_distribution_drift(predictions, baseline_stats or {}, threshold, rng)

    return {
        "overall_drift_detected": bool(
            confidence_results["drift_detected"] or class_dist_results["drift_detected"]
        ),
        "num_samples": len(filtered_logs),
        "confidence_drift": confidence_results,
        "class_distribution_drift": class_dist_results,
        "confidence_stats": calculate_confidence_metrics(confidences),
        "class_distribution": {
            "class_0_count": predictions.count(0),
            "class_1_count": predictions.count(1),
            "total": len(predictions),
        },
    }
