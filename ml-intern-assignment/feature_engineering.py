import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Mapping


KNOWN_PERMISSIONS = (
    "accounts",
    "camera",
    "contacts",
    "loc.coarse",
    "loc.fine",
    "net.state",
    "phone.state",
    "sms",
    "storage.read",
    "wifi.state",
)

SENSORS = ("accel", "baro", "grav", "gyro", "light", "mag", "prox", "rot")
SENSOR_STATS = ("mean", "var", "n")

NUMERIC_COLUMNS = (
    "handshake_ms",
    "retry_count",
    "sensor_consistency",
    "session_duration_s",
    "scan_duration_ms",
    "visible_network_count",
    "battery_level",
    "storage_free_ratio",
    "ram_used_ratio",
    "process_count",
    "step_ratio",
    "hour_of_day",
    "noise_a",
    "noise_b",
    "noise_c",
)

TIMESTAMP_FEATURES = ("event_hour", "event_dow", "event_month")
CATEGORICAL_FEATURES = (
    "connection_type",
    "os_family",
    "app_build_channel",
    "ua_version",
)
SENSOR_FEATURES = tuple(
    feature
    for sensor in SENSORS
    for feature in (
        f"{sensor}_present",
        *(f"{sensor}_{stat}" for stat in SENSOR_STATS),
    )
)
AGGREGATE_SENSOR_FEATURES = (
    "sensor_count",
    "sensor_mean_avg",
    "sensor_var_avg",
    "sensor_sample_count",
)
FEATURE_COLUMNS = (
    *NUMERIC_COLUMNS,
    *TIMESTAMP_FEATURES,
    *SENSOR_FEATURES,
    *AGGREGATE_SENSOR_FEATURES,
    *KNOWN_PERMISSIONS,
    *CATEGORICAL_FEATURES,
)

_UA_VERSION = re.compile(r"(\d+\.\d+\.\d+)")


class InvalidRecord(ValueError):
    """Raised when a source session cannot be safely transformed."""


def _number(value: Any, field: str, *, missing_ok: bool = True) -> float:
    if value is None or str(value).strip() == "":
        if missing_ok:
            return math.nan
        raise InvalidRecord(f"{field} is missing")

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidRecord(f"{field} is not numeric: {value!r}") from exc

    if math.isnan(number) and missing_ok:
        return math.nan
    if not math.isfinite(number):
        raise InvalidRecord(f"{field} must be finite")
    return number


def transform_session(row: Mapping[str, Any]) -> dict[str, Any]:
    """Convert one raw session row to the model's stable feature schema."""
    session_id = row.get("session_id")
    if session_id is None or str(session_id).strip() == "":
        raise InvalidRecord("session_id is missing")

    timestamp = row.get("event_ts")
    if timestamp is None or str(timestamp).strip() == "":
        raise InvalidRecord("event_ts is missing")
    try:
        parsed_timestamp = datetime.fromisoformat(
            str(timestamp).strip().replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise InvalidRecord(f"event_ts is invalid: {timestamp!r}") from exc
    if parsed_timestamp.tzinfo is None:
        parsed_timestamp = parsed_timestamp.replace(tzinfo=timezone.utc)

    payload_text = row.get("sensor_payload")
    try:
        payload = json.loads(payload_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise InvalidRecord("sensor_payload is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise InvalidRecord("sensor_payload must be a JSON object")

    features: dict[str, Any] = {
        column: _number(row.get(column), column) for column in NUMERIC_COLUMNS
    }
    features.update(
        event_hour=parsed_timestamp.hour,
        event_dow=parsed_timestamp.weekday(),
        event_month=parsed_timestamp.month,
    )

    all_means: list[float] = []
    all_variances: list[float] = []
    total_samples = 0.0
    sensor_count = 0
    for sensor in SENSORS:
        stats = payload.get(sensor)
        if stats is None:
            features[f"{sensor}_present"] = 0
            for stat in SENSOR_STATS:
                features[f"{sensor}_{stat}"] = math.nan
            continue
        if not isinstance(stats, dict):
            raise InvalidRecord(f"sensor_payload.{sensor} must be an object")

        sensor_count += 1
        features[f"{sensor}_present"] = 1
        for stat in SENSOR_STATS:
            value = _number(stats.get(stat), f"sensor_payload.{sensor}.{stat}")
            features[f"{sensor}_{stat}"] = value
            if stat == "mean" and math.isfinite(value):
                all_means.append(value)
            elif stat == "var" and math.isfinite(value):
                all_variances.append(value)
            elif stat == "n" and math.isfinite(value):
                total_samples += value

    features.update(
        sensor_count=sensor_count,
        sensor_mean_avg=(sum(all_means) / len(all_means)) if all_means else math.nan,
        sensor_var_avg=(
            sum(all_variances) / len(all_variances) if all_variances else math.nan
        ),
        sensor_sample_count=total_samples,
    )

    permission_set = {
        permission.strip()
        for permission in str(row.get("granted_permissions") or "").split(";")
        if permission.strip()
    }
    features.update(
        {permission: int(permission in permission_set) for permission in KNOWN_PERMISSIONS}
    )

    user_agent = str(row.get("client_ua") or "")
    version_match = _UA_VERSION.search(user_agent)
    features["ua_version"] = version_match.group(1) if version_match else "unknown"
    for column in ("connection_type", "os_family", "app_build_channel"):
        value = row.get(column)
        features[column] = str(value).strip() if value is not None and str(value).strip() else "unknown"

    return features
