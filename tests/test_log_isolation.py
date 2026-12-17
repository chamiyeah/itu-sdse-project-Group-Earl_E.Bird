"""The tests must never write into the real artifacts folder.

Dagger runs the tests with VIAL_ARTIFACT_DIR set to the folder that is later
copied into the serving image, so a log line written by a test would end up in
production.
"""
import os
import subprocess
import sys
from pathlib import Path


def test_tests_do_not_write_into_the_artifact_dir(tmp_path):
    artifact_dir = tmp_path / "real-artifacts"
    artifact_dir.mkdir()
    # This file calls api._predict, which appends to the inference log
    test_file = Path(__file__).parent / "test_serving_consistency.py"

    # A new process, because the API reads VIAL_ARTIFACT_DIR when it is imported
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(test_file)],
        env={**os.environ, "VIAL_ARTIFACT_DIR": str(artifact_dir)},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert list(artifact_dir.iterdir()) == []
