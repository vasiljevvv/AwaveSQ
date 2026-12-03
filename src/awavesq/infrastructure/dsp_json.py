"""Versioned JSON serialization for vendor-neutral DSP profiles."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from awavesq.domain.dsp import DspChannelConfig, DspEqBand, DspProfile


def profile_to_dict(profile: DspProfile) -> dict[str, Any]:
    return asdict(profile)


def profile_from_dict(payload: dict[str, Any]) -> DspProfile:
    try:
        version = payload["schema_version"]
        if version != 1:
            raise ValueError(f"Unsupported DSP profile schema version: {version}")
        channels = tuple(
            DspChannelConfig(
                channel_id=str(channel["channel_id"]),
                preamp_db=float(channel.get("preamp_db", 0.0)),
                delay_ms=float(channel.get("delay_ms", 0.0)),
                polarity_inverted=bool(channel.get("polarity_inverted", False)),
                eq_bands=tuple(
                    DspEqBand(
                        frequency_hz=float(band["frequency_hz"]),
                        gain_db=float(band["gain_db"]),
                        q=float(band["q"]),
                    )
                    for band in channel.get("eq_bands", [])
                ),
            )
            for channel in payload["channels"]
        )
        return DspProfile(
            name=str(payload["name"]),
            sample_rate_hz=int(payload["sample_rate_hz"]),
            channels=channels,
            schema_version=int(version),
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
    temporary.write_text(serialized + "\n", encoding="utf-8")
    temporary.replace(destination)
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
