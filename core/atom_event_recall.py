"""Select private-chat events from this turn's native, authorized hits only."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..storage.external_api_store import REPLACE_SCOPE
from .organize_atoms import atom_scope, earliest, guarded_read, parents


@dataclass(frozen=True)
class Window:
    origin: str
    persona: str | None
    scope: str
    bound: bool
    limit: int
    candidates: int


async def _has_live_pair(db, scope, origin, persona):
    # Use only ownership/lifecycle columns here. A revoked batch or an
    # event with a single surviving parent cannot justify a wider search.
    # The hit snapshot below still checks the exact grants and contents.
    return await db.execute_fetchall(
        """SELECT 1 FROM organize_atom_refs r
          JOIN external_api_keys k ON k.id=r.key_id AND k.created_at=r.issued
          JOIN memory_atoms a ON a.id=r.atom_id
          JOIN documents d ON d.id=a.parent_memory_id AND d.doc_id=r.parent_uid
          WHERE r.scope=? AND k.revoked_at IS NULL
            AND json_array_length(k.scopes)=1 AND json_extract(k.scopes,'$[0]')=?
            AND json_array_length(k.allowed_scopes)=1
            AND json_extract(k.allowed_scopes,'$[0]')=?
            AND json_array_length(k.allowed_personas)=1
            AND json_extract(k.allowed_personas,'$[0]')=?
            AND a.status='active' AND a.expires_at>?
            AND a.session_id=? AND a.persona_id=?
            AND coalesce(json_extract(d.metadata,'$.status'),'active')='active'
          GROUP BY r.event_id HAVING count(DISTINCT d.id)>1 LIMIT 1""",
        (scope, REPLACE_SCOPE, origin, persona, time.time(), origin, persona),
    )


async def window_for(engine, access, origin, private, limit):
    """A dedicated scope opts in at first commit. Never rely on RAM after restart."""
    db = getattr(engine, "db_connection", None)
    if db is None or not isinstance(getattr(engine, "db_path", None), (str, Path)):
        return None
    tables = await db.execute_fetchall(
        "SELECT name FROM sqlite_master WHERE type='table' "
        "AND name IN ('organize_revisions','organize_atom_refs')"
    )
    if not tables:
        return None
    scope = atom_scope(origin, access.persona_id)
    if not any(r[0] == "organize_atom_refs" for r in tables):
        if await db.execute_fetchall(
            "SELECT 1 FROM organize_revisions WHERE scope=? LIMIT 1", (scope,)
        ):
            raise ValueError("Missing atom reference store")
        return None
    bound = bool(
        private
        and access.allowed
        and access.scope == origin
        and access.persona_id
        and access.recall_persona_id == access.persona_id
        and not access.extra_read_scopes
    )
    count = limit
    if (
        bound
        and engine.atom_enabled
        and not engine.config.get("rerank_enabled")
        and await _has_live_pair(db, scope, origin, access.persona_id)
    ):
        # One search, no second vector or remote rerank request. Widen only
        # while collecting candidates, not the number of injected events.
        count = max(limit, min(20, 2 * limit + 6))
    return Window(origin, access.persona_id, scope, bound, limit, count)


def _read(db, ids, window, enabled):
    """One snapshot covers ownership, atom content, versions and grant revocation."""
    db.execute("BEGIN")
    marks = ",".join("?" for _ in ids)
    docs = db.execute(
        f"SELECT id,doc_id,metadata FROM documents WHERE id IN ({marks})", ids
    ).fetchall()
    states = {key: (uid, json.loads(raw)) for key, uid, raw in docs}
    refs = db.execute(
        f"""SELECT d.id,r.atom_id,r.scope,r.stamp,r.event_id,r.position,
                   k.scopes,k.allowed_scopes,k.allowed_personas
            FROM documents d JOIN organize_atom_refs r ON d.doc_id=r.parent_uid
            LEFT JOIN external_api_keys k ON k.id=r.key_id AND k.created_at=r.issued
                 AND k.revoked_at IS NULL WHERE d.id IN ({marks})""",
        ids,
    )
    claimed, valid = set(), {}
    for key, aid, scope, stamp, event, pos, rights, origins, roles in refs:
        claimed.add(key)
        if (
            scope == window.scope
            and rights
            and json.loads(rights) == [REPLACE_SCOPE]
            and json.loads(origins) == [window.origin]
            and json.loads(roles) == [window.persona]
        ):
            valid[(key, aid, stamp)] = (event, pos)
    # Limit the post-undo guard to previously selected parents. Another
    # document in this chat may use an unrelated native visibility policy.
    scopes = {
        atom_scope(m.get("session_id"), m.get("persona_id")) for _, m in states.values()
    }
    scopes.add(window.scope)
    remaining = {uid: k for k, (uid, _) in states.items() if k not in claimed}
    protected = set(claimed)
    if remaining:
        prior = db.execute(
            f"""SELECT DISTINCT p.value FROM organize_revisions r
                CROSS JOIN json_each(r.payload, '$.parents') p
                WHERE r.scope IN ({",".join("?" for _ in scopes)})
                  AND r.request_id IS NOT NULL
                  AND p.value IN ({",".join("?" for _ in remaining)})""",
            (*scopes, *remaining),
        )
        protected.update(remaining[row[0]] for row in prior)
    live = (
        parents(db, protected, window.origin, window.persona)
        if enabled and window.bound
        else {}
    )
    return states, claimed, protected, valid, live


def _entry(ordered):
    """Keep only metadata applicable to the visible facts, never the raw summary."""
    ordered.sort(key=lambda x: x[0])
    _, lead, _, _ = ordered[0]
    metas = [parent.metadata for _, _, parent, _ in ordered]
    owners = {}
    tags = []
    for meta in metas:
        for person in meta.get("participant_identities") or ():
            owners[str(person["sender_id"])] = person
        tags.extend(meta.get("time_tags") or ())
    stamp = max(m["create_time"] for m in metas)
    return {
        "id": lead["id"],
        "score": max(r["score"] for _, r, _, _ in ordered),
        "content": " ".join(f.content for _, _, _, f in ordered),
        "timestamp": stamp,
        "metadata": {
            "create_time": stamp,
            "importance": max(m.get("importance", 0.5) for m in metas),
            "time_tags": list(dict.fromkeys(tags)),
            "participant_identities": list(owners.values()),
            "retrieved_atom_ids": [f.atom_id for _, _, _, f in ordered],
        },
        "source_ids": list(dict.fromkeys(row["id"] for _, row, _, _ in ordered)),
    }


def _resolve(engine, window, hits, query, fallback, db):
    ids = list(dict.fromkeys(h["id"] for h in hits if h.get("id") is not None))
    if not ids:
        return hits[: window.limit], None
    states, claimed, protected, links, live = _read(
        db, ids, window, engine.atom_enabled
    )
    db.rollback()
    result = _select(
        engine, window, hits, query, fallback, states, claimed, protected, links, live
    )
    return result, earliest(live)


def _select(
    engine, window, hits, query, fallback, states, claimed, protected, links, live
):
    units = {}
    fillers = {}
    ready = []
    now = time.time()
    for rank, hit in enumerate(hits):
        key = hit.get("id")
        if key is not None and key not in states:
            continue
        if key not in protected:
            ready.append((rank, 0, hit))
            continue
        meta = states[key][1]
        atom_ids = hit["metadata"].get("retrieved_atom_ids") or []
        parent = live.get(key)
        if parent is None or not engine.atom_enabled or not atom_ids:
            continue
        # Cache entries and recent/previous fallbacks are not authority to
        # retrieve a new sibling. Only consume atoms already in this hit.
        facts = [f for f in parent.facts if f.atom_id in atom_ids and f.expires > now]
        if key not in claimed:
            if facts:
                ready.append(
                    (
                        rank,
                        0,
                        dict(
                            hit,
                            content="\n".join(dict.fromkeys(f.content for f in facts)),
                            metadata={
                                **meta,
                                "retrieved_atom_ids": [f.atom_id for f in facts],
                            },
                        ),
                    )
                )
            continue
        for fact in facts:
            ref = links.get((key, fact.atom_id, fact.stamp))
            if ref is None:
                continue
            group, pos = ref
            # Never complete a ranked event with a previous/recent hit or
            # give a filler for that same event a second injection slot.
            # Keep all selected facts from the first filler parent, including
            # corrections in a multi-part standalone. Do not mix filler parents.
            pool = fillers if key in fallback else units
            first, members = pool.setdefault(group, (rank, []))
            if pool is units or rank == first:
                members.append((pos, hit, parent, fact))
    for group, candidate in fillers.items():
        units.setdefault(group, candidate)
    # Native rank remains primary. Break ties *within* a mixed parent by the
    # host tokenizer, so a useful standalone fact can still win one slot.
    if units:
        tokens = set(engine.text_processor.tokenize(query, True))
        for rank, members in units.values():
            entry = _entry(members)
            affinity = len(
                tokens.intersection(
                    engine.text_processor.tokenize(entry["content"], True)
                )
            )
            ready.append((rank, -affinity, entry))
    ready.sort(key=lambda x: x[:2])
    return [row for _, _, row in ready[: window.limit]]


async def resolve(engine, window, hits, query, recalled, check_access, project):
    fallback = {
        m.doc_id
        for m in recalled
        if {"previous_turn", "recent_memory"}.intersection(m.score_breakdown or {})
    }
    path = Path(engine.db_path).resolve().as_uri() + "?mode=ro"
    return await guarded_read(
        engine,
        path,
        lambda db: _resolve(engine, window, hits, query, fallback, db),
        check_access,
        project=project,
    )
