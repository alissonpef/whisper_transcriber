-- Histórico local (Seção 5.9). Aplicado por history/store.py; versão em PRAGMA user_version.
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS entries (
    id               INTEGER PRIMARY KEY,
    created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    kind             TEXT    NOT NULL CHECK (kind IN ('dictation', 'question')),
    text             TEXT    NOT NULL,                -- ditado final ou pergunta transcrita
    raw_text         TEXT,                            -- saída bruta do STT
    answer           TEXT,                            -- só kind='question'
    context_excerpt  TEXT,                            -- ≤ 500 chars do clipboard usado
    backend          TEXT    CHECK (backend IN ('local', 'gemini') OR backend IS NULL),
    stt_model        TEXT    NOT NULL,
    device           TEXT    NOT NULL,
    audio_secs       REAL    NOT NULL DEFAULT 0,
    latency_ms       INTEGER,
    pinned           INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_entries_created ON entries (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_entries_kind_created ON entries (kind, created_at DESC);

-- fts5:begin (omitido quando o SQLite não tem FTS5: busca por LIKE)
-- FTS5 external content; acento-insensível (remove_diacritics 2 = remoção correta em todo Latin)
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
