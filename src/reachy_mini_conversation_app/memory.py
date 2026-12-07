import os
import asyncio
import hashlib
import logging
from pathlib import Path
from dataclasses import field, dataclass

from openai import APIError
from pydantic import BaseModel, ConfigDict
from openai.resources.beta.agents.memory_stores.notes import AsyncNotes


logger = logging.getLogger(__name__)
MAX_LEGACY_BYTES = 32 * 1024


class _LegacySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    memories: list[str]


@dataclass(frozen=True)
class HouseholdMemory:
    """Access one household's OpenAI memory notes."""

    notes: AsyncNotes
    store_id: str
    _import_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False, compare=False)

    async def migrate(self, instance_path: str | Path | None) -> bool:
        """Return whether every legacy note is verified and its local snapshot is retired."""
        if instance_path is None:
            data_root = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share")
            instance_path = data_root / "reachy_mini_conversation_app"
        path = Path(instance_path).expanduser() / "memory.json"
        async with self._import_lock:
            try:
                with path.open("rb") as source:
                    original = source.read(MAX_LEGACY_BYTES + 1)
                if len(original) > MAX_LEGACY_BYTES:
                    logger.warning("Legacy memory exceeds %d bytes at %s", MAX_LEGACY_BYTES, path)
                    return False
                snapshot = _LegacySnapshot.model_validate_json(original)
                if snapshot.memories:
                    existing = {note.path: note.id async for note in self.notes.list(self.store_id)}
                    for index, content in enumerate(snapshot.memories):
                        digest = hashlib.sha256(content.encode()).hexdigest()
                        note_path = f"reachy-import/{index}-{digest}.md"
                        note_id = existing.get(note_path)
                        if note_id is None:
                            created = await self.notes.create(self.store_id, path=note_path, content=content)
                            note_id = created.id
                        verified = await self.notes.retrieve(note_id, store_id=self.store_id)
                        if verified.path != note_path or verified.content != content:
                            logger.warning("Hosted memory failed verification against %s", path)
                            return False

                if path.read_bytes() != original:
                    logger.warning("Legacy memory changed during import at %s", path)
                    return False
                path.unlink()
            except FileNotFoundError:
                return True
            except (APIError, OSError, ValueError) as error:
                logger.warning("Household memory import pending at %s (%s)", path, type(error).__name__)
                return False
            logger.info("Migrated %d household memories to OpenAI", len(snapshot.memories))
            return True
