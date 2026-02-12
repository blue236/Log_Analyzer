from __future__ import annotations

import argparse
import json
from pathlib import Path

from .features import extract_feature_rows
from .model import LogAnomalyDetector
from .parser import parse_dlt_file


def cmd_train(args: argparse.Namespace) -> int:
    records = parse_dlt_file(args.input)
    rows = extract_feature_rows(records)
    detector = LogAnomalyDetector()
    detector.fit(rows)
    detector.save(args.model_out)
    print(f"trained={len(rows)} model={args.model_out}")
    return 0


def cmd_detect(args: argparse.Namespace) -> int:
    detector = LogAnomalyDetector.load(args.model)
    records = parse_dlt_file(args.input)
    rows = extract_feature_rows(records)
    labels = detector.predict_labels(rows)
    scores = detector.decision_scores(rows)

    out = []
    for rec, label, score in zip(records, labels, scores):
        out.append(
            {
                "timestamp": rec.timestamp,
                "ecu": rec.ecu,
                "app": rec.app,
                "context": rec.context,
                "level": rec.level,
                "message": rec.message,
                "label": label,
                "score": float(score),
            }
        )

    abnormal = [x for x in out if x["label"] == "abnormal"]
    print(json.dumps({"total": len(out), "abnormal": len(abnormal), "results": out}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DLT abnormal log analyzer")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train model on baseline normal logs")
    p_train.add_argument("--input", required=True, type=str)
    p_train.add_argument("--model-out", required=True, type=str)
    p_train.set_defaults(func=cmd_train)

    p_detect = sub.add_parser("detect", help="Detect abnormal logs in a file")
    p_detect.add_argument("--input", required=True, type=str)
    p_detect.add_argument("--model", required=True, type=str)
    p_detect.set_defaults(func=cmd_detect)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    Path(args.input).expanduser().resolve()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
