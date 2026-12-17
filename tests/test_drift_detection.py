#Unit tests for vial_classifier.drift.detection (copied fromnotebook 02, cell 19 and adapted).

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from vial_classifier.drift.detection import (
    KS_PVALUE_THRESHOLD,
    append_inference_log,
    calculate_confidence_metrics,
    check_class_distribution_drift,
    check_confidence_drift,
    detect_drift,
    filter_logs_by_time,
    load_inference_logs,
)

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)

BASELINE = {
    "class_distribution": {"class_0_count": 24, "class_1_count": 88, "total": 112},
    "prediction_distribution": {"pred_0_count": 24, "pred_1_count": 88, "total": 112},
    "confidence_statistics": {"mean": 0.7, "std": 0.3, "min": 0.0, "max": 1.0},
}


def rng():
    return np.random.default_rng(0)


def log(prediction, confidence, days_ago=0):
    return {
        "timestamp": (NOW - timedelta(days=days_ago)).isoformat(),
        "prediction": prediction,
        "confidence": confidence,
    }


#log file , 7 days
def test_load_missing_log_returns_empty_list(tmp_path):
    assert load_inference_logs(tmp_path / "missing.json") == []


@pytest.mark.parametrize("content", ["not json", '{"a": 1}'])
def test_load_unreadable_or_non_list_log_returns_empty_list(tmp_path, content):
    path = tmp_path / "inference_log.json"
    path.write_text(content)

    assert load_inference_logs(path) == []


def test_append_creates_the_file_and_keeps_earlier_entries(tmp_path):
    path = tmp_path / "sub" / "inference_log.json"

    append_inference_log(path, {"n": 1})
    append_inference_log(path, {"n": 2})

    assert json.loads(path.read_text()) == [{"n": 1}, {"n": 2}]


def test_append_replaces_a_corrupt_log(tmp_path):
    path = tmp_path / "inference_log.json"
    path.write_text("not json")

    append_inference_log(path, {"n": 1})

    assert load_inference_logs(path) == [{"n": 1}]


def test_append_failure_does_not_raise(tmp_path):
    directory = tmp_path / "is_a_directory"
    directory.mkdir()

    append_inference_log(directory, {"n": 1})  # cannot write a file over a directory


#time filter 

def test_filter_keeps_only_the_last_n_days():
    logs = [log(1, 0.9, days_ago=1), log(1, 0.9, days_ago=8)]

    assert filter_logs_by_time(logs, days=7, now=NOW) == [logs[0]]


def test_filter_keeps_entries_with_unreadable_timestamp_and_drops_missing_ones():
    """Characterization of cell 19: a bad timestamp is kept, a missing one is dropped."""
    bad = {"timestamp": "yesterday", "prediction": 1, "confidence": 0.9}
    missing = {"prediction": 1, "confidence": 0.9}

    assert filter_logs_by_time([bad, missing], now=NOW) == [bad]


#confidence drift
def test_confidence_drift_needs_two_samples():
    result = check_confidence_drift([0.7], BASELINE, rng=rng())

    assert result == {
        "ks_statistic": 0.0,
        "ks_pvalue": 1.0,
        "drift_detected": False,
        "threshold_ks": KS_PVALUE_THRESHOLD,
    }


def test_confidence_drift_without_baseline_is_not_tested():
    assert check_confidence_drift([0.1, 0.2], {}, rng=rng())["drift_detected"] is False


def test_confidences_like_the_baseline_show_no_drift():
    confidences = np.random.default_rng(1).normal(0.7, 0.3, size=200)

    result = check_confidence_drift(confidences, BASELINE, rng=rng())

    assert result["drift_detected"] is False
    assert result["ks_pvalue"] >= KS_PVALUE_THRESHOLD
    assert result["mean_diff"] < 0.1


def test_shifted_confidences_show_drift():
    confidences = np.random.default_rng(1).normal(0.2, 0.05, size=200)

    result = check_confidence_drift(confidences, BASELINE, rng=rng())

    assert result["drift_detected"] is True
    assert result["ks_pvalue"] < KS_PVALUE_THRESHOLD
    assert result["current_mean"] == pytest.approx(0.2, abs=0.02)
    assert result["baseline_mean"] == 0.7


def test_mean_shift_alone_is_drift():
    """A mean difference above 0.1 is drift even when the KS test is not significant."""
    baseline = {"confidence_statistics": {"mean": 0.5, "std": 0.0}}

    result = check_confidence_drift([0.65, 0.65], baseline, rng=rng())

    assert result["mean_diff"] == pytest.approx(0.15)
    assert result["drift_detected"] is True


#class distribution drift

def test_class_drift_without_predictions_is_not_tested():
    assert check_class_distribution_drift([], BASELINE, rng=rng())["ks_pvalue"] == 1.0


def test_predictions_like_the_baseline_show_no_drift():
    predictions = [0] * 24 + [1] * 88

    result = check_class_distribution_drift(predictions, BASELINE, rng=rng())

    assert result["drift_detected"] is False


def test_flipped_predictions_show_drift():
    predictions = [0] * 88 + [1] * 24

    result = check_class_distribution_drift(predictions, BASELINE, rng=rng())

    assert result["drift_detected"] is True
    assert result["ks_pvalue"] < KS_PVALUE_THRESHOLD


def test_predictions_are_compared_with_the_predicted_classes_not_the_labels():
    """The model predicts more clean vials than there are: that is not drift."""
    baseline = {
        "class_distribution": {"class_0_count": 22, "class_1_count": 86, "total": 108},
        "prediction_distribution": {"pred_0_count": 40, "pred_1_count": 68, "total": 108},
    }
    predictions = [0] * 400 + [1] * 680  # same proportions as prediction_distribution

    result = check_class_distribution_drift(predictions, baseline, rng=rng())

    assert result["drift_detected"] is False


#detect drift
def test_detect_drift_without_logs():
    result = detect_drift([], baseline_stats=BASELINE, now=NOW)

    assert result["num_samples"] == 0
    assert result["overall_drift_detected"] is False
    assert result["error"] == "No logs found"


def test_detect_drift_summarizes_the_window():
    logs = [log(1, 0.9), log(0, 0.2), log(1, 0.8), log(1, 0.99, days_ago=30)]

    result = detect_drift(logs, days=7, baseline_stats=BASELINE, rng=rng(), now=NOW)

    assert result["num_samples"] == 3
    assert result["class_distribution"] == {"class_0_count": 1, "class_1_count": 2, "total": 3}
    assert result["confidence_stats"] == calculate_confidence_metrics([0.9, 0.2, 0.8])
    assert set(result["confidence_drift"]) >= {"ks_statistic", "ks_pvalue", "drift_detected"}


def test_detect_drift_flags_drift_when_one_test_fires():
    logs = [log(0, 0.05) for _ in range(100)]

    result = detect_drift(logs, baseline_stats=BASELINE, rng=rng(), now=NOW)

    assert result["confidence_drift"]["drift_detected"] is True
    assert result["class_distribution_drift"]["drift_detected"] is True
    assert result["overall_drift_detected"] is True


def test_detect_drift_skips_missing_values():
    logs = [log(1, None), {**log(None, 0.5)}]

    result = detect_drift(logs, baseline_stats=BASELINE, rng=rng(), now=NOW)

    assert result["num_samples"] == 2
    assert result["class_distribution"]["total"] == 1
    assert result["confidence_stats"]["mean"] == 0.5


def test_detect_drift_result_is_json_serializable():
    logs = [log(1, 0.9), log(0, 0.2)]

    result = detect_drift(logs, baseline_stats=BASELINE, rng=rng(), now=NOW)

    assert json.loads(json.dumps(result)) == result


def test_detect_drift_gives_the_same_answer_every_time():
    """Without an rng argument, like in the API, the random baseline samples are fixed."""
    logs = [log(1, 0.9), log(0, 0.2), log(1, 0.8), log(1, 0.6)] * 10

    first = detect_drift(logs, baseline_stats=BASELINE, now=NOW)
    second = detect_drift(logs, baseline_stats=BASELINE, now=NOW)

    assert first == second
