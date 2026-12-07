import unittest
from pathlib import Path

from notebook_runtime import load_feature_namespace


NOTEBOOK = Path(__file__).resolve().parents[1] / "model.ipynb"
FEATURES = load_feature_namespace(NOTEBOOK)
InvalidRecord = FEATURES["InvalidRecord"]
KNOWN_PERMISSIONS = FEATURES["KNOWN_PERMISSIONS"]
transform_session = FEATURES["transform_session"]


def valid_row() -> dict[str, str]:
    return {
        "session_id": "session-1",
        "event_ts": "2026-09-01T01:01:53.087714Z",
        "sensor_payload": '{"accel":{"mean":0.4,"var":1.2,"n":20}}',
        "granted_permissions": "accounts;wifi.state",
        "client_ua": "GCApp/4.8.1 (os_a; build=stable)",
        "connection_type": "wifi",
        "os_family": "os_a",
        "app_build_channel": "stable",
    }


class NotebookFeatureTests(unittest.TestCase):
    def test_features_use_stable_schema_and_binary_permissions(self) -> None:
        features = transform_session(valid_row())

        self.assertEqual(features["accounts"], 1)
        self.assertEqual(features["wifi.state"], 1)
        self.assertEqual(features["camera"], 0)
        self.assertEqual(features["accel_present"], 1)
        self.assertEqual(features["accel_n"], 20.0)
        self.assertEqual(features["event_hour"], 1)
        self.assertEqual(features["ua_version"], "4.8.1")
        self.assertEqual(
            sum(features[permission] for permission in KNOWN_PERMISSIONS), 2
        )

    def test_malformed_timestamp_is_rejected(self) -> None:
        row = valid_row()
        row["event_ts"] = ""

        with self.assertRaisesRegex(InvalidRecord, "event_ts is missing"):
            transform_session(row)

    def test_malformed_sensor_json_is_rejected(self) -> None:
        row = valid_row()
        row["sensor_payload"] = '{"accel":'

        with self.assertRaisesRegex(InvalidRecord, "not valid JSON"):
            transform_session(row)

    def test_nonnumeric_measurement_is_rejected(self) -> None:
        row = valid_row()
        row["handshake_ms"] = "N/A"

        with self.assertRaisesRegex(InvalidRecord, "handshake_ms is not numeric"):
            transform_session(row)


if __name__ == "__main__":
    unittest.main()
