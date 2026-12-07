import json
from uuid import uuid4
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from agents.tool_context import ToolContext

from reachy_mini import ReachyMini
from tests.support.memory import NoteService
from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app.memory import HouseholdMemory
from reachy_mini_conversation_app.tools.types import ToolDependencies
from reachy_mini_conversation_app.tools.manage_memory import manage_memory


@pytest.fixture
def dependencies(tmp_path: Path, hosted_memory: HouseholdMemory) -> ToolDependencies:
    """Bind the tool to a fresh app instance and household."""
    return ToolDependencies(
        reachy_mini=MagicMock(spec=ReachyMini),
        movement_manager=MagicMock(spec=MovementManager),
        memory=hosted_memory,
        instance_path=tmp_path,
    )


async def _invoke(
    dependencies: ToolDependencies, *, call_id: str | None = None, **request: object
) -> dict[str, object]:
    arguments = json.dumps({"request": request}, ensure_ascii=False)
    context = ToolContext(
        dependencies, tool_name="manage_memory", tool_call_id=call_id or uuid4().hex, tool_arguments=arguments
    )
    result = await manage_memory.on_invoke_tool(context, arguments)
    assert isinstance(result, dict)
    return result


@pytest.mark.asyncio
async def test_remember_recall_correct_and_forget_only_the_requested_note(
    dependencies: ToolDependencies, note_service: NoteService, tmp_path: Path
) -> None:
    """Exercise the public tool and protect a concurrent edit and an unrelated preference."""
    await _invoke(dependencies, action="remember", content="Enjoys music.")
    assert await _invoke(dependencies, action="remember", content="Любит шахматы.") == {"status": "updated"}
    original = list(note_service.notes.values())[-1]
    note_id, revision = original.id, original.revision
    recalled = await _invoke(dependencies, action="recall")
    assert recalled["next_after"] is None
    recalled_notes = recalled["memories"]
    assert isinstance(recalled_notes, list)
    assert {"note_id": note_id, "revision": revision, "content": "Любит шахматы."} in recalled_notes
    assert await _invoke(
        dependencies, action="correct", note_id=note_id, revision=revision, content="Любит шахматы."
    ) == {"status": "unchanged"}
    assert await _invoke(dependencies, action="correct", note_id=note_id, revision=revision, content="Любит го.") == {
        "status": "updated"
    }
    assert "error" in await _invoke(dependencies, action="forget", note_id=note_id, revision=revision)
    assert note_service.notes[note_id].content == "Любит го."
    assert await _invoke(
        dependencies, action="forget", note_id=note_id, revision=note_service.notes[note_id].revision
    ) == {"status": "updated"}
    assert [note.content for note in note_service.notes.values()] == ["Enjoys music."]
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_recall_pages_through_all_notes(dependencies: ToolDependencies, note_service: NoteService) -> None:
    """Allow the model to retrieve notes beyond the first page."""
    for index in range(21):
        await _invoke(dependencies, action="remember", content=f"Preference {index}")
    first = await _invoke(dependencies, action="recall")
    second = await _invoke(dependencies, action="recall", after=first["next_after"])
    final_note = list(note_service.notes.values())[-1]
    assert second == {
        "memories": [{"note_id": final_note.id, "revision": final_note.revision, "content": "Preference 20"}],
        "next_after": None,
    }


@pytest.mark.asyncio
async def test_storage_failure_never_confirms_a_change(
    tmp_path: Path, dependencies: ToolDependencies, note_service: NoteService, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep an unimported snapshot intact and its contents out of the log."""
    (tmp_path / "memory.json").write_text('{"memories": "private legacy text"}')
    result = await _invoke(dependencies, action="remember", content="Private preference.")
    assert "error" in result
    assert not note_service.notes
    assert "private legacy text" not in caplog.text
    assert (tmp_path / "memory.json").is_file()


@pytest.mark.asyncio
async def test_replayed_create_cannot_duplicate_a_note(
    dependencies: ToolDependencies, note_service: NoteService
) -> None:
    """Recover a repeated tool call without appending the same note twice."""
    for _ in range(2):
        await _invoke(dependencies, action="remember", content="Likes Go.", call_id="call_original")
    assert [note.content for note in note_service.notes.values()] == ["Likes Go."]
