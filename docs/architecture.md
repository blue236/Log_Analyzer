# AI Abnormal Log Analyzer (Automotive DLT) — Software Architecture

## 1) Goal
Detect abnormal patterns in automotive DLT logs with a practical, deployable ML pipeline that can be trained on baseline normal logs and used for online/offline inference.

## 2) High-Level Architecture

```text
[DLT Log Source]
    └─> Ingestion Layer
         └─ parser.py  (DLT-like normalization)
              └─ Feature Layer
                   └─ features.py (numeric + categorical + text features)
                        └─ Detection Layer
                             └─ model.py (Isolation Forest + TF-IDF + OHE)
                                  └─ Serving Layer
                                       └─ cli.py (train/detect), API-ready
                                            └─ Outputs
                                                 ├─ abnormal events
                                                 ├─ anomaly scores
                                                 └─ summary metrics
```

## 3) Components
- **Ingestion/Parser**
  - Supports common DLT-like text formats.
  - Normalizes key fields: timestamp, ecu, app, context, level, message.
- **Feature Engineering**
  - Categorical: ecu/app/context/level
  - Numeric: message length, digit ratio, uppercase ratio, entropy, level index
  - Text: message body (TF-IDF)
- **Anomaly Model**
  - Isolation Forest for unsupervised anomaly detection.
  - Good first choice when abnormal labels are scarce.
- **Interface**
  - CLI training (`train`) and inference (`detect`)
  - Model artifact persisted via joblib.

## 4) Data Flow
1. Baseline log file (normal behavior) → parser → feature rows
2. `fit()` trains unsupervised detector
3. New log file → parser/features → `predict_labels` + `decision_scores`
4. Output JSON contains per-record labels and confidence-like scores

## 5) Testing Strategy
- **Unit tests** for parsing and model behavior
- **Persistence tests** for save/load consistency
- Synthetic abnormal samples for regression checks

## 6) Next-phase Enhancements
- Real binary DLT decoder integration (if required by exact source format)
- Time-window/session features and sequence anomaly models (LSTM/Transformer)
- Active learning loop with analyst feedback
- Drift monitoring and scheduled retraining
