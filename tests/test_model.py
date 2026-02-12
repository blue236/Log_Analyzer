from pathlib import Path

from dlt_analyzer.features import extract_feature_rows
from dlt_analyzer.model import DetectorConfig, LogAnomalyDetector
from dlt_analyzer.parser import parse_dlt_lines


def _train_lines():
    return [
        f"2026-02-12T10:00:{i:02d}.000 ECU1 APP1 CTX1 INFO cycle ok speed={40 + (i % 3)}"
        for i in range(80)
    ]


def _detect_lines():
    normal = [
        f"2026-02-12T11:00:{i:02d}.000 ECU1 APP1 CTX1 INFO cycle ok speed={42 + (i % 2)}"
        for i in range(10)
    ]
    abnormal = [
        "2026-02-12T11:01:01.000 ECU9 APP9 CTX9 FATAL kernel panic memory corruption 0xDEADBEEF",
        "2026-02-12T11:01:02.000 ECU8 APP8 CTX8 ERROR watchdog reset flood flood flood !!!!",
    ]
    return normal + abnormal


def test_fit_predict_and_persistence(tmp_path: Path):
    train_rows = extract_feature_rows(parse_dlt_lines(_train_lines()))

    model = LogAnomalyDetector(DetectorConfig(contamination=0.15, random_state=7))
    model.fit(train_rows)

    detect_rows = extract_feature_rows(parse_dlt_lines(_detect_lines()))
    labels = model.predict_labels(detect_rows)
    scores = model.decision_scores(detect_rows)

    assert len(labels) == len(detect_rows)
    normal_scores = scores[:-2]
    abnormal_scores = scores[-2:]
    assert abnormal_scores.min() < normal_scores.mean()

    out = tmp_path / "detector.joblib"
    model.save(str(out))
    loaded = LogAnomalyDetector.load(str(out))
    labels2 = loaded.predict_labels(detect_rows)
    assert labels2 == labels
