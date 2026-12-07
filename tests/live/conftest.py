import os

import pytest

from tests.support.memory import NoteService
import reachy_mini_conversation_app.realtime as realtime_module
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.memory import HouseholdMemory


@pytest.fixture(autouse=True)
def require_live_credentials() -> None:
    """Fail explicitly selected paid evaluations before opening a session without credentials."""
    if not os.getenv("OPENAI_API_KEY", "").strip():
        pytest.fail("Set OPENAI_API_KEY to run paid evaluations selected with -m live")


@pytest.fixture
def live_notes(
    hosted_memory: HouseholdMemory, note_service: NoteService, monkeypatch: pytest.MonkeyPatch
) -> NoteService:
    """Run the real voice model against an isolated household."""
    monkeypatch.setattr(config, "OPENAI_MEMORY_STORE_ID", hosted_memory.store_id)
    monkeypatch.setattr(realtime_module, "HouseholdMemory", lambda notes, store_id: hosted_memory)
    return note_service
