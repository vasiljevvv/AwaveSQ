"""Versioned JSON serialization for vendor-neutral DSP profiles."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from awavesq.domain.dsp import DspChannelConfig, DspEqBand, DspProfile


def profile_to_dict(profile: DspProfile) -> dict[str, Any]:
    payload = asdict(profile)
    payload["channels"] = [
        {**channel, "eq_bands": list(channel["eq_bands"])}
        for channel in payload["channels"]
    ]
    return payload


def _require_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a JSON number.")
    return float(value)


def _require_string(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string.")
    return value


def _require_object(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object.")
    return value


def profile_from_dict(payload: dict[str, Any]) -> DspProfile:
    try:
        version = payload["schema_version"]
        if isinstance(version, bool) or not isinstance(version, int):
            raise ValueError("schema_version must be an integer.")
        if version != 1:
            raise ValueError(f"Unsupported DSP profile schema version: {version}")

        raw_channels = payload["channels"]
        if not isinstance(raw_channels, list):
            raise ValueError("channels must be a JSON array.")
        channels: list[DspChannelConfig] = []
        for index, raw_channel in enumerate(raw_channels):
            channel = _require_object(raw_channel, f"channels[{index}]")
            raw_bands = channel.get("eq_bands", [])
            if not isinstance(raw_bands, list):
                raise ValueError(f"channels[{index}].eq_bands must be a JSON array.")
            bands: list[DspEqBand] = []
            for band_index, raw_band in enumerate(raw_bands):
                band = _require_object(raw_band, f"channels[{index}].eq_bands[{band_index}]")
                bands.append(
                    DspEqBand(
                        frequency_hz=_require_number(band["frequency_hz"], "frequency_hz"),
                        gain_db=_require_number(band["gain_db"], "gain_db"),
                        q=_require_number(band["q"], "q"),
                    )
                )
            polarity = channel.get("polarity_inverted", False)
            if not isinstance(polarity, bool):
                raise ValueError("polarity_inverted must be a JSON boolean.")
            channels.append(
                DspChannelConfig(
                    channel_id=_require_string(channel["channel_id"], "channel_id"),
                    preamp_db=_require_number(channel.get("preamp_db", 0.0), "preamp_db"),
                    delay_ms=_require_number(channel.get("delay_ms", 0.0), "delay_ms"),
                    polarity_inverted=polarity,
                    eq_bands=tuple(bands),
                )
            )

        sample_rate = payload["sample_rate_hz"]
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise ValueError("sample_rate_hz must be an integer.")
        name = _require_string(payload["name"], "name")
        return DspProfile(
            name=name,
            sample_rate_hz=sample_rate,
            channels=tuple(channels),
            schema_version=version,
        )
    except (KeyError, TypeError, ValueError) as error:
        if isinstance(error, ValueError) and str(error).startswith("Unsupported DSP"):
            raise
        raise ValueError(f"Invalid DSP profile document: {error}") from error


def write_dsp_profile(profile: DspProfile, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    serialized = json.dumps(profile_to_dict(profile), ensure_ascii=False, indent=2)
    try:
        temporary.write_text(serialized + "\n", encoding="utf-8")
        temporary.replace(destination)
    except OSError:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def read_dsp_profile(path: str | Path) -> DspProfile:
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read DSP profile: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("DSP profile root must be a JSON object.")
    return profile_from_dict(payload)
