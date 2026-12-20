-- Local history (Section 5.9). Applied by history/store.py; schema version in PRAGMA user_version.
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS entries (
    id               INTEGER PRIMARY KEY,
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    kind             TEXT    NOT NULL CHECK (kind IN ('dictation', 'question')),
    text             TEXT    NOT NULL,                -- final dictation or transcribed question
    raw_text         TEXT,                            -- raw STT output
    answer           TEXT,                            -- kind='question' only
    context_excerpt  TEXT,                            -- <= 500 chars of clipboard context used
    backend          TEXT    CHECK (backend IN ('local', 'gemini') OR backend IS NULL),
    stt_model        TEXT    NOT NULL,
    device           TEXT    NOT NULL,
    audio_secs       REAL    NOT NULL DEFAULT 0,
    latency_ms       INTEGER,
    pinned           INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_entries_created ON entries (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_entries_kind_created ON entries (kind, created_at DESC);

-- fts5:begin (omitted when SQLite lacks FTS5: falls back to LIKE search)
-- FTS5 external content; accent-insensitive (remove_diacritics 2 handles full Latin)
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    text, answer, context_excerpt,
    content = 'entries', content_rowid = 'id',
    tokenize = "unicode61 remove_diacritics 2"
);

CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts (rowid, text, answer, context_excerpt)
    VALUES (new.id, new.text, new.answer, new.context_excerpt);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts (entries_fts, rowid, text, answer, context_excerpt)
    VALUES ('delete', old.id, old.text, old.answer, old.context_excerpt);
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts (entries_fts, rowid, text, answer, context_excerpt)
    VALUES ('delete', old.id, old.text, old.answer, old.context_excerpt);
    INSERT INTO entries_fts (rowid, text, answer, context_excerpt)
    VALUES (new.id, new.text, new.answer, new.context_excerpt);
END;
-- fts5:end

PRAGMA user_version = 1;
