from typing import Protocol

class MemoryOrganizeService(Protocol):
    """Link live facts in one private conversation under a background grant."""

    async def pending(
        self, *, grant: str, origin: str, cursor: list | None = None, limit: int = 20
    ) -> dict: ...
    async def publish(
        self, revision: str, request_id: str, groups: list, *, grant: str, origin: str
    ) -> int: ...
    async def undo(
        self, revision: str, batch: int, *, grant: str, origin: str
    ) -> int: ...
