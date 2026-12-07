import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.support.memory import NoteService
from reachy_mini_conversation_app.memory import MAX_LEGACY_BYTES, HouseholdMemory


@pytest.mark.asyncio
async def test_legacy_import_resumes_after_partial_write_and_never_resurrects_forgotten_notes(
    tmp_path: Path, hosted_memory: HouseholdMemory, note_service: NoteService, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover an interrupted import without duplicating notes or replaying a completed import."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    instance = tmp_path / "reachy_mini_conversation_app"
    instance.mkdir()
    path = instance / "memory.json"
    memories = ["Любит книги.\nОсобенно о космосе.", "家庭喜欢音乐。", "家庭喜欢音乐。"]
    original = json.dumps({"memories": memories}, ensure_ascii=False).encode()
    path.write_bytes(original)
    with patch.object(hosted_memory.notes, "retrieve", side_effect=OSError("interrupted")):
        assert not await hosted_memory.migrate(None)
    assert path.read_bytes() == original
    assert len(note_service.notes) == 1

    await hosted_memory.migrate(None)
    assert [note.content for note in note_service.notes.values()] == memories
    assert not path.exists()
    note_service.notes.clear()
    await hosted_memory.migrate(None)
    assert not note_service.notes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents", [b"{", b'{"memories":42}', b'{"memories":[],"unexpected":1}', b"x" * (MAX_LEGACY_BYTES + 1)]
)
async def test_invalid_legacy_file_is_preserved(
    tmp_path: Path, hosted_memory: HouseholdMemory, note_service: NoteService, contents: bytes
) -> None:
    """Preserve corrupt or oversized files for recovery."""
    path = tmp_path / "memory.json"
    path.write_bytes(contents)
    assert not await hosted_memory.migrate(tmp_path)
    assert path.read_bytes() == contents
    assert not note_service.notes


@pytest.mark.asyncio
async def test_missing_and_empty_snapshots_need_no_remote_access(
    tmp_path: Path, hosted_memory: HouseholdMemory
) -> None:
    """Start fresh or retire an empty legacy file offline."""
    with patch.object(hosted_memory.notes, "list", side_effect=AssertionError):
        await hosted_memory.migrate(tmp_path)
        path = tmp_path / "memory.json"
        path.write_text('{"memories":[]}')
        await hosted_memory.migrate(tmp_path)
        assert not path.exists()


@pytest.mark.asyncio
async def test_mismatched_hosted_content_keeps_plaintext(
    tmp_path: Path, hosted_memory: HouseholdMemory, note_service: NoteService
) -> None:
    """A conflicting hosted edit must survive a migration retry."""
    path = tmp_path / "memory.json"
    path.write_text('{"memories":["original"]}')
    with patch.object(hosted_memory.notes, "retrieve", side_effect=OSError):
        assert not await hosted_memory.migrate(tmp_path)
    next(iter(note_service.notes.values())).content = "changed remotely"
    assert not await hosted_memory.migrate(tmp_path)
    assert path.read_text() == '{"memories":["original"]}'
    assert next(iter(note_service.notes.values())).content == "changed remotely"
