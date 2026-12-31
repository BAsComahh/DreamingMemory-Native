"""Select private-chat events from this turn's native, authorized hits only."""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ..storage import organize_store as store
from ..storage.external_api_store import ATOM_SCOPE
from .organize_atoms import (
    atom_scope,
    available,
    earliest,
    guarded_read,
    parents,
    source_day,
)


@dataclass(frozen=True)
class Window:
    origin: str
    persona: str | None
    scope: str
    bound: bool
    limit: int
    candidates: int
    batch: int


async def _has_live_pair(db, scope, origin, persona):
    # Only a live, authorized link between distinct parents warrants a wider
    # candidate window. The final snapshot checks ownership and content again.
    return await db.execute_fetchall(
        """SELECT 1 FROM organize_atom_parents p
          JOIN organize_atom_batches b ON b.scope=p.scope AND b.revision=p.revision
          JOIN organize_atom_refs r ON r.parent_uid=p.parent_uid
          JOIN external_api_keys k ON k.id=b.key_id AND k.created_at=b.issued
          JOIN memory_atoms a ON a.id=r.atom_id
          JOIN documents d ON d.id=a.parent_memory_id AND d.doc_id=r.parent_uid
          WHERE p.scope=? AND k.revoked_at IS NULL
            AND json_array_length(k.scopes)=1 AND json_extract(k.scopes,'$[0]')=?
            AND json_array_length(k.allowed_scopes)=1
            AND json_extract(k.allowed_scopes,'$[0]')=?
            AND json_array_length(k.allowed_personas)=1
            AND json_extract(k.allowed_personas,'$[0]')=?
            AND a.status='active' AND a.expires_at>?
            AND a.session_id=? AND a.persona_id=?
            AND coalesce(json_extract(d.metadata,'$.status'),'active')='active'
          GROUP BY r.event_id HAVING count(DISTINCT d.id)>1 LIMIT 1""",
        (scope, ATOM_SCOPE, origin, persona, time.time(), origin, persona),
    )


async def window_for(engine, access, origin, private, limit):
    db = getattr(engine, "db_connection", None)
    if db is None or not isinstance(getattr(engine, "db_path", None), (str, Path)):
        return None
    scope = atom_scope(origin, access.persona_id)
    bound = bool(
        private
        and access.allowed
        and access.scope == origin
        and access.persona_id
        and access.recall_persona_id == access.persona_id
        and not access.extra_read_scopes
    )
    count, batch = limit, 0
    if bound and store.installed(await db.execute_fetchall(store.TABLES)):
        batch = (await db.execute_fetchall(store.LATEST, (scope,)))[0][0]
        if (
            batch
            and available(engine)
            and not engine.config.get("rerank_enabled")
            and await _has_live_pair(db, scope, origin, access.persona_id)
        ):
            count = max(limit, min(20, 2 * limit + 6))
    return Window(origin, access.persona_id, scope, bound, limit, count, batch)


async def identities(engine, recalled):
    """Bind ranked, previous-turn and filler hits before reading the profile."""
    ids = tuple(m.doc_id for m in recalled if m.doc_id is not None)
    if not ids:
        return {}
    return dict(
        await engine.db_connection.execute_fetchall(
            f"SELECT id,doc_id FROM documents WHERE id IN ({','.join('?' for _ in ids)})",
            ids,
        )
    )


def _read(db, uids, window, enabled):
    """One snapshot covers only the selected parents, their facts and grants."""
    marks = ",".join("?" for _ in uids)
    docs = db.execute(
        f"SELECT id,doc_id,metadata FROM documents WHERE id IN ({marks})", tuple(uids)
    )
    states = {k: json.loads(raw) for k, uid, raw in docs if uid and uids[k] == uid}
    claimed, protected, valid = set(), set(), {}
    if not store.installed(db.execute(store.TABLES)):
        return states, claimed, protected, valid, {}
    refs = db.execute(
        f"""SELECT d.id,p.scope,p.revision,r.atom_id,r.stamp,r.event_id,r.position,
                   k.scopes,k.allowed_scopes,k.allowed_personas
            FROM documents d JOIN organize_atom_parents p ON d.doc_id=p.parent_uid
            LEFT JOIN organize_atom_refs r ON r.parent_uid=p.parent_uid
            LEFT JOIN organize_atom_batches b ON b.scope=p.scope AND b.revision=p.revision
            LEFT JOIN external_api_keys k ON k.id=b.key_id AND k.created_at=b.issued
                 AND k.revoked_at IS NULL WHERE d.id IN ({marks})""",
        tuple(uids),
    )
    for key, scope, revision, aid, stamp, event, pos, rights, origins, roles in refs:
        protected.add(key)
        if revision is not None or scope != window.scope:
            claimed.add(key)
        if (
            scope == window.scope
            and rights
            and event
            and json.loads(rights) == [ATOM_SCOPE]
            and json.loads(origins) == [window.origin]
            and json.loads(roles) == [window.persona]
        ):
            valid[(key, aid, stamp)] = (event, pos)
    live = {}
    if (
        protected
        and enabled
        and window.bound
        and db.execute(store.LATEST, (window.scope,)).fetchone()[0] == window.batch
    ):
        live = parents(
            db, protected.intersection(states), window.origin, window.persona
        )
    return states, claimed, protected, valid, live


def _entry(ordered):
    """Keep only metadata applicable to the visible facts, never the raw summary."""
    ordered.sort(key=lambda x: x[0])
    _, lead, _, _ = ordered[0]
    metas = [parent.metadata for _, _, parent, _ in ordered]
    owners = {}
    for meta in metas:
        for person in meta.get("participant_identities") or ():
            owners[str(person["sender_id"])] = person
    stamp = max(m["create_time"] for m in metas)
    return {
        "id": lead["id"],
        "score": max(r["score"] for _, r, _, _ in ordered),
        "content": " ".join(f.content for _, _, _, f in ordered),
        "timestamp": stamp,
        "metadata": {
            "create_time": stamp,
            "importance": max(m.get("importance", 0.5) for m in metas),
            "key_facts": [fact.content for _, _, _, fact in ordered],
            "fact_sources": [
                {
                    "source_id": hit["id"],
                    "atom_id": fact.atom_id,
                    "date": source_day(parent.metadata),
                    # Keep a short, non-date label such as "Monday" as
                    # original wording. Never attach multiple parent days.
                    "label": tags[0]
                    if (
                        len(tags := parent.metadata.get("time_tags") or ()) == 1
                        and len(tags[0]) <= 24
                        and tags[0].isalpha()
                    )
                    else None,
                }
                for _, hit, parent, fact in ordered
            ],
            "participant_identities": list(owners.values()),
            "retrieved_atom_ids": [f.atom_id for _, _, _, f in ordered],
        },
        "source_ids": list(dict.fromkeys(row["id"] for _, row, _, _ in ordered)),
    }


def _resolve(engine, window, hits, query, fallback, uids, db):
    if not uids:
        return [], None
    states, claimed, protected, links, live = _read(db, uids, window, available(engine))
    from . import native_events

    expiry = earliest(live)
    for hit in hits:
        key = hit["id"]
        meta = states.get(key, {})
        if not (native_events.managed(meta) or native_events.managed(hit["metadata"])):
            continue
        view = None
        if (
            window.bound
            and available(engine)
            and meta.get("session_id") == window.origin
            and meta.get("persona_id") == window.persona
        ):
            view = native_events.live_view(db, key, hit["metadata"])
        if (
            not view
            or hit["content"] != view[0]
            or hit["metadata"].get("retrieved_atom_ids")
            != view[1]["retrieved_atom_ids"]
        ):
            states.pop(key, None)
            continue
        hit["metadata"] = view[1]
        if meta.get("dream_event"):
            # One native hit, no completion by looking up other document text.
            hit["source_ids"] = view[1]["consolidated_from"]
        expiry = min(expiry, view[2]) if expiry is not None else view[2]
    result = _select(
        engine, window, hits, query, fallback, states, claimed, protected, links, live
    )
    return result, expiry


def _select(
    engine, window, hits, query, fallback, states, claimed, protected, links, live
):
    units = {}
    fillers = {}
    ready = []
    now = time.time()
    for rank, hit in enumerate(hits):
        key = hit.get("id")
        if key not in states:
            continue
        meta = states[key]
        if key not in protected:
            # Honor the native policy (including archived channel scopes),
            # but never carry a hit across a change of owner or visibility.
            if all(
                hit["metadata"].get(field) == meta.get(field)
                for field in (
                    "session_id",
                    "source_session_id",
                    "persona_id",
                    "adapter_id",
                    "create_time",
                    "status",
                    "superseded_by",
                    "visibility",
                    "disclosed",
                )
            ):
                ready.append((rank, 0, hit))
            continue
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
                                **(
                                    hit["metadata"]
                                    if meta.get("dream_restored")
                                    else meta
                                ),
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


async def resolve(engine, window, hits, query, recalled, uids, check_access):
    fallback = {
        m.doc_id
        for m in recalled
        if {"previous_turn", "recent_memory"}.intersection(m.score_breakdown or {})
    }
    path = Path(engine.db_path).resolve().as_uri() + "?mode=ro"
    return await guarded_read(
        engine,
        path,
        lambda db: _resolve(engine, window, hits, query, fallback, uids, db),
        check_access,
    )
