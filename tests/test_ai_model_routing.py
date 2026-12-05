from __future__ import annotations

import pytest

from awavesq.application.ports.ai_model import (
    BackendAvailability,
    DataSensitivity,
    ModelBackend,
    RoutePreference,
    select_backend,
)


@pytest.mark.parametrize(
    ("preference", "sensitivity", "availability", "expected"),
    [
        (
            RoutePreference.AUTO,
            DataSensitivity.STANDARD,
            BackendAvailability(cloud=True, local=True),
            ModelBackend.CLOUD,
        ),
        (
            RoutePreference.AUTO,
            DataSensitivity.STANDARD,
            BackendAvailability(cloud=False, local=True),
            ModelBackend.LOCAL,
        ),
        (
            RoutePreference.AUTO,
            DataSensitivity.SENSITIVE,
            BackendAvailability(cloud=True, local=True),
            ModelBackend.LOCAL,
        ),
        (
            RoutePreference.CLOUD_PREFERRED,
            DataSensitivity.STANDARD,
            BackendAvailability(cloud=True, local=True),
            ModelBackend.CLOUD,
        ),
        (
            RoutePreference.CLOUD_PREFERRED,
            DataSensitivity.SENSITIVE,
            BackendAvailability(cloud=True, local=True),
            ModelBackend.LOCAL,
        ),
        (
            RoutePreference.LOCAL_ONLY,
            DataSensitivity.STANDARD,
            BackendAvailability(cloud=True, local=True),
            ModelBackend.LOCAL,
        ),
    ],
)
def test_select_backend_respects_privacy_and_preference(
    preference: RoutePreference,
    sensitivity: DataSensitivity,
    availability: BackendAvailability,
    expected: ModelBackend,
) -> None:
    assert select_backend(preference, sensitivity, availability) is expected


@pytest.mark.parametrize(
    ("preference", "sensitivity", "availability"),
    [
        (
            RoutePreference.AUTO,
            DataSensitivity.SENSITIVE,
            BackendAvailability(cloud=True, local=False),
        ),
        (
            RoutePreference.LOCAL_ONLY,
            DataSensitivity.STANDARD,
            BackendAvailability(cloud=True, local=False),
        ),
        (
            RoutePreference.CLOUD_PREFERRED,
            DataSensitivity.STANDARD,
            BackendAvailability(cloud=False, local=False),
        ),
    ],
)
def test_select_backend_fails_closed_when_no_permitted_backend_exists(
    preference: RoutePreference,
    sensitivity: DataSensitivity,
    availability: BackendAvailability,
) -> None:
    with pytest.raises(RuntimeError, match="No permitted AI backend"):
        select_backend(preference, sensitivity, availability)


def test_select_backend_rejects_untyped_policy_values() -> None:
    with pytest.raises(TypeError, match="RoutePreference"):
        select_backend("cloud", DataSensitivity.STANDARD, BackendAvailability(True, True))  # type: ignore[arg-type]
