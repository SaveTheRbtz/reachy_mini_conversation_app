from collections.abc import AsyncIterator

import httpx2
import pytest
import pytest_asyncio
from openai import AsyncOpenAI

from tests.support.memory import NoteService
from reachy_mini_conversation_app.memory import HouseholdMemory


def pytest_configure(config: pytest.Config) -> None:
    """Keep developer configuration out of test collection and restore it afterwards."""
    environment = pytest.MonkeyPatch()
    environment.setenv("REACHY_MINI_SKIP_DOTENV", "1")
    for name in (
        "REACHY_MINI_CUSTOM_PROFILE",
        "OPENAI_VOICE",
        "OPENAI_MEMORY_STORE_ID",
        "REACHY_MINI_APP_TIMEOUT_MINUTES",
    ):
        environment.delenv(name, raising=False)
    config.add_cleanup(environment.undo)


@pytest.fixture
def note_service() -> NoteService:
    """Give each case its own household and revisions."""
    return NoteService()


@pytest_asyncio.fixture
async def hosted_memory(note_service: NoteService) -> AsyncIterator[HouseholdMemory]:
    """Use the production SDK with an isolated notes transport."""
    async with AsyncOpenAI(
        api_key="test",
        base_url="https://memory.example/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(note_service.handle)),
        max_retries=0,
    ) as client:
        yield HouseholdMemory(client.beta.agents.memory_stores.notes, "test-household")
