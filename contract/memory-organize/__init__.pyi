from typing import Protocol

class MemoryOrganizeService(Protocol):
    """Separate, opt-in background capability for one private conversation."""

    async def pending(
        self,
        *,
        grant: str,
        origin: str,
        cursor: list | None = None,
        limit: int = 20,
        replace: bool = False,
        atom_events: bool = False,
    ) -> dict: ...
    async def candidates(
        self, source_id: int, part: int, *, grant: str, origin: str, limit: int = 5
    ) -> dict: ...
    async def publish(
        self,
        revision: str,
        request_id: str,
        groups: list,
        *,
        grant: str,
        origin: str,
        replace: bool = False,
        atom_events: bool = False,
    ) -> int: ...
    async def undo(
        self,
        revision: str,
        batch: int,
        *,
        grant: str,
        origin: str,
        replace: bool = False,
        atom_events: bool = False,
    ) -> int: ...
