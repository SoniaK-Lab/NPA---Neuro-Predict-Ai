"""The prediction service must never silently serve untrained scores."""
import asyncio

import pytest

from app.services.ai_model_service import (
    AIModelService, ModelUnavailableError, settings,
)


@pytest.fixture
def unavailable_service(monkeypatch):
    # Avoid loading any local checkpoint in these tests.
    monkeypatch.setattr(AIModelService, "_initialize_model", lambda self: None)
    return AIModelService()


@pytest.mark.parametrize("environment", ["development", "test", "staging", "production"])
def test_missing_weights_fail_closed(unavailable_service, monkeypatch, environment):
    monkeypatch.setattr(settings, "ENVIRONMENT", environment)
    monkeypatch.setattr(settings, "ALLOW_MOCK_PREDICTIONS", False)
    with pytest.raises(ModelUnavailableError):
        asyncio.run(unavailable_service.predict({"age": 70}))


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_mock_cannot_be_enabled_outside_development(unavailable_service, monkeypatch, environment):
    monkeypatch.setattr(settings, "ENVIRONMENT", environment)
    monkeypatch.setattr(settings, "ALLOW_MOCK_PREDICTIONS", True)
    with pytest.raises(ModelUnavailableError):
        asyncio.run(unavailable_service.predict({"age": 70}))


def test_explicit_development_mock_is_identified_and_deterministic(unavailable_service, monkeypatch):
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
    monkeypatch.setattr(settings, "ALLOW_MOCK_PREDICTIONS", True)
    first = asyncio.run(unavailable_service.predict({"age": 70}))
    second = asyncio.run(unavailable_service.predict({"age": 70}))
    assert first == second
    assert first["weights_loaded"] is False
    assert first["model_name"] == "MockPredictionModel"


def test_inconsistent_loaded_state_fails_closed(unavailable_service, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_MOCK_PREDICTIONS", True)
    unavailable_service.weights_loaded = True
    unavailable_service.model = None
    with pytest.raises(ModelUnavailableError):
        asyncio.run(unavailable_service.predict({}))


def test_feature_vector_has_expected_length(unavailable_service):
    assert unavailable_service.extract_features({"age": 70, "gender": "male"}).shape == (50,)

def test_checkpoint_state_requires_loaded_model(unavailable_service, monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_MOCK_PREDICTIONS", False)
    unavailable_service.weights_loaded = True
    unavailable_service.model = object()
    unavailable_service.use_mock = False
    assert unavailable_service.availability() == "unavailable"
    unavailable_service.preprocessing = (object(), object())
    assert unavailable_service.availability() == "checkpoint_loaded"
    unavailable_service.use_mock = True
    assert unavailable_service.availability() == "unavailable"
