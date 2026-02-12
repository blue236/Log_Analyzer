from dlt_analyzer.parser import parse_dlt_lines


def test_parse_mixed_formats():
    lines = [
        "2026-02-12T10:00:00.100 ECU1 APP1 CTX1 INFO Engine started",
        "2026-02-12 10:00:01,200 [ECU2] [APP2] [CTX2] [ERROR] Sensor timeout",
        "2026-02-12T10:00:02.100 ECU=ECU3 APP=APP3 CTX=CTX3 LEVEL=WARN Voltage drop",
    ]
    recs = parse_dlt_lines(lines)
    assert len(recs) == 3
    assert recs[0].ecu == "ECU1"
    assert recs[1].level == "ERROR"
    assert recs[2].context == "CTX3"
