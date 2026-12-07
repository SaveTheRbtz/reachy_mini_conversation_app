import json
from uuid import uuid4

import httpx2
from openai.types.beta.agents.memory_stores import MemoryNote


class NoteService:
    """Serve the hosted notes protocol for one isolated test household."""

    def __init__(self) -> None:
        """Start with an empty memory store."""
        self.notes: dict[str, MemoryNote] = {}

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        """Handle the SDK's revision-checked requests without contacting OpenAI."""
        collection = "/v1/agents/memory_stores/test-household/notes"
        assert request.headers["OpenAI-Beta"] == "agents=v1"
        payload = json.loads(request.content) if request.content else {}
        if request.url.path == collection:
            if request.method == "GET":
                notes = list(self.notes.values())
                after = request.url.params.get("after")
                start = list(self.notes).index(after) + 1 if after else 0
                page = notes[start : start + int(request.url.params.get("limit", "20"))]
                return httpx2.Response(
                    200,
                    json={
                        "data": [note.model_dump(exclude={"content"}) for note in page],
                        "has_more": start + len(page) < len(notes),
                        "last_id": page[-1].id if page else None,
                    },
                )
            assert request.method == "POST"
            if any(note.path == payload["path"] for note in self.notes.values()):
                return httpx2.Response(409, json={"error": "path already exists"})
            note = MemoryNote(id=uuid4().hex, created_at=1, updated_at=1, revision=1, **payload)
            self.notes[note.id] = note
            return httpx2.Response(200, json=note.model_dump())

        assert request.url.path.startswith(collection + "/")
        note_id = request.url.path.rsplit("/", 1)[-1]
        if note_id not in self.notes:
            return httpx2.Response(404, json={"error": "unknown note"})
        note = self.notes[note_id]
        if request.method == "GET":
            return httpx2.Response(200, json=note.model_dump())
        if int(payload.get("expected_revision", request.url.params.get("expected_revision"))) != note.revision:
            return httpx2.Response(409, json={"error": "stale revision"})
        if request.method == "DELETE":
            del self.notes[note_id]
            return httpx2.Response(200, json={"id": note_id, "deleted": True})
        assert request.method == "POST"
        note.content = payload["content"]
        note.revision += 1
        return httpx2.Response(200, json=note.model_dump())
