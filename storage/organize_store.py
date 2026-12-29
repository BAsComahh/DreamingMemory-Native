"""Private atom links and idempotent receipts. All writes share one transaction."""

TABLES = """SELECT name FROM sqlite_master WHERE type='table' AND name IN
    ('organize_revisions','organize_atom_batches','organize_atom_parents','organize_atom_refs')"""


def installed(rows):
    names = {r[0] for r in rows}
    if "organize_revisions" in names:
        raise ValueError("Incompatible organization preview database")
    if names and len(names) != 3:
        raise ValueError("Missing atom organization table")
    return bool(names)


def install(db):
    # No DDL in the default recall path or during pending(). Each statement
    # participates in the publishing transaction (no implicit executescript commit).
    db.execute(
        """CREATE TABLE organize_atom_batches (
            scope TEXT NOT NULL, revision INTEGER NOT NULL, request_hash TEXT,
            fingerprint TEXT, key_id INTEGER, issued REAL,
            PRIMARY KEY (scope, revision), UNIQUE (scope, request_hash))"""
    )
    # Keep only an indexed parent guard after undo. Even an old parent that
    # lost its atom_types marker must never fall back to the stale summary.
    db.execute(
        """CREATE TABLE organize_atom_parents (
            parent_uid TEXT PRIMARY KEY, scope TEXT NOT NULL, revision INTEGER)"""
    )
    db.execute(
        "CREATE INDEX idx_atom_parent_batch ON organize_atom_parents(scope,revision)"
    )
    db.execute(
        """CREATE TABLE organize_atom_refs (
            parent_uid TEXT NOT NULL, atom_id INTEGER NOT NULL, stamp TEXT NOT NULL,
            event_id TEXT NOT NULL, position INTEGER NOT NULL,
            PRIMARY KEY (parent_uid, atom_id))"""
    )


LATEST = "SELECT COALESCE(MAX(revision),0) FROM organize_atom_batches WHERE scope=?"


def active_batch(db, scope):
    # Receipts keep increasing on undo. Only bound parents identify a batch
    # that can still be undone, including after revocation or expiry.
    return db.execute(
        "SELECT COALESCE(MAX(revision),0) FROM organize_atom_parents WHERE scope=?",
        (scope,),
    ).fetchone()[0]


def lookup(db, scope, request_hash, fingerprint):
    prior = db.execute(
        "SELECT revision,fingerprint FROM organize_atom_batches WHERE scope=? AND request_hash=?",
        (scope, request_hash),
    ).fetchone()
    if prior and prior[1] != fingerprint:
        raise ValueError("Request fingerprint conflict")
    return prior[0] if prior else None


def publish(db, scope, revision, request_hash, fingerprint, key, entries):
    db.execute(
        "INSERT INTO organize_atom_batches VALUES (?,?,?,?,?,?)",
        (scope, revision, request_hash, fingerprint, key.id, key.created_at),
    )
    uids = {row[0] for row in entries}
    linked = db.executemany(
        """INSERT INTO organize_atom_parents VALUES (?,?,?)
           ON CONFLICT(parent_uid) DO UPDATE SET revision=excluded.revision
           WHERE revision IS NULL AND scope=excluded.scope""",
        [(uid, scope, revision) for uid in uids],
    )
    if linked.rowcount != len(uids):
        raise ValueError("Atom parent already bound")
    db.executemany("INSERT INTO organize_atom_refs VALUES (?,?,?,?,?)", entries)


def undo(db, scope, batch, next_revision):
    args = (scope, batch)
    removed = db.execute(
        """DELETE FROM organize_atom_refs WHERE parent_uid IN
           (SELECT parent_uid FROM organize_atom_parents WHERE scope=? AND revision=?)""",
        args,
    )
    if not removed.rowcount:
        raise ValueError("Nothing to undo")
    db.execute(
        "UPDATE organize_atom_parents SET revision=NULL WHERE scope=? AND revision=?",
        args,
    )
    db.execute(
        "INSERT INTO organize_atom_batches (scope,revision) VALUES (?,?)",
        (scope, next_revision),
    )
