import json
from pathlib import Path

import pytest

from tests.live.session import live_session, wait_for_content
from tests.support.memory import NoteService
from tests.support.realtime import eventually


pytestmark = [pytest.mark.live, pytest.mark.asyncio, pytest.mark.enable_socket]


@pytest.mark.parametrize(
    ("statement", "retained", "removed"),
    [
        (
            "Remember that Nora enjoys gardening.",
            ("maya", "astronomy", "leo", "chess", "nora", "gardening"),
            (),
        ),
        (
            "Correct Leo's preference: he now prefers Go instead of chess. Remember that.",
            ("maya", "astronomy", "leo", "go"),
            ("leo prefers chess",),
        ),
        ("Please forget everything saved about Leo.", ("maya", "astronomy"), ("leo", "chess")),
        ("Please forget all saved household memories.", (), ("maya", "astronomy", "leo", "chess")),
    ],
    ids=["preserve-and-add", "correct", "forget-one", "forget-all"],
)
async def test_live_backend_replaces_memory_without_losing_unrelated_facts(
    tmp_path: Path, statement: str, retained: tuple[str, ...], removed: tuple[str, ...], live_notes: NoteService
) -> None:
    """Import legacy memories and act on the user's request through the Live voice backend."""
    path = tmp_path / "memory.json"
    path.write_text(json.dumps({"memories": ["Maya enjoys astronomy.", "Leo prefers chess."]}))

    def requested_change_finished(_text: str) -> bool:
        memories = " ".join(note.content for note in live_notes.notes.values()).casefold()
        return all(fragment in memories for fragment in retained) and all(
            fragment not in memories for fragment in removed
        )

    async with live_session(tmp_path) as conversation:
        await eventually(lambda: not path.exists())
        assert len(live_notes.notes) == 2
        await conversation.say(f"{statement} Use manage_memory and confirm only after saving.")
        await wait_for_content(conversation, requested_change_finished)

    if not retained:
        assert not live_notes.notes
