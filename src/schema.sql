-- Relational SQL schema for Iraqi Arabic Dialect Identification
-- Supports both SQLite 3.x and PostgreSQL (use SERIAL/BIGSERIAL or AUTOINCREMENT per target engine).
-- Canonical target dialects: 'baghdad', 'mosul', 'southern', 'middle_euphrates'.

-- 1. Curated & split dialect samples
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_dataset VARCHAR(150) NOT NULL,
    source_record_id VARCHAR(128),
    raw_text TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    dialect VARCHAR(32) NOT NULL CHECK (dialect IN ('baghdad', 'mosul', 'southern', 'middle_euphrates')),
    original_label VARCHAR(64),
    governorate VARCHAR(64),
    word_count INTEGER NOT NULL CHECK (word_count >= 0),
    char_count INTEGER NOT NULL CHECK (char_count >= 0),
    split VARCHAR(16) NOT NULL CHECK (split IN ('train', 'val', 'test')),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (clean_text)
);

CREATE INDEX IF NOT EXISTS idx_samples_dialect_split
    ON samples (dialect, split);

CREATE INDEX IF NOT EXISTS idx_samples_governorate
    ON samples (governorate);

-- 2. Regional n-gram lexicon (character & word n-grams extracted/sorted during training)
CREATE TABLE IF NOT EXISTS ngrams_lexicon (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ngram VARCHAR(255) NOT NULL,
    n INTEGER NOT NULL CHECK (n BETWEEN 1 AND 6),
    ngram_type VARCHAR(16) NOT NULL DEFAULT 'word' CHECK (ngram_type IN ('word', 'char')),
    dialect VARCHAR(32) NOT NULL CHECK (dialect IN ('baghdad', 'mosul', 'southern', 'middle_euphrates')),
    frequency INTEGER NOT NULL DEFAULT 0 CHECK (frequency >= 0),
    score REAL NOT NULL DEFAULT 0.0,
    is_regional_marker BOOLEAN NOT NULL DEFAULT 0,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (ngram, n, ngram_type, dialect)
);

CREATE INDEX IF NOT EXISTS idx_ngrams_dialect_score
    ON ngrams_lexicon (dialect, score DESC);

CREATE INDEX IF NOT EXISTS idx_ngrams_lookup
    ON ngrams_lexicon (ngram, ngram_type);

-- 3. Inference request & prediction audit log (supports كاشف اللهجات & model evaluation)
CREATE TABLE IF NOT EXISTS predictions_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    input_text TEXT NOT NULL,
    clean_text TEXT NOT NULL,
    predicted_dialect VARCHAR(32) NOT NULL CHECK (predicted_dialect IN ('baghdad', 'mosul', 'southern', 'middle_euphrates')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    probabilities_json TEXT NOT NULL,
    matched_ngrams_json TEXT,
    model_version VARCHAR(64) NOT NULL DEFAULT 'v1',
    latency_ms REAL,
    user_feedback_dialect VARCHAR(32) CHECK (
        user_feedback_dialect IS NULL
        OR user_feedback_dialect IN ('baghdad', 'mosul', 'southern', 'middle_euphrates')
    ),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions_log (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_predictions_dialect
    ON predictions_log (predicted_dialect);

-- 4. Dialect guessing game rounds (supports لعب اللهجات)
CREATE TABLE IF NOT EXISTS game_rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id VARCHAR(128) NOT NULL,
    sample_id INTEGER NOT NULL,
    prompt_text TEXT NOT NULL,
    true_dialect VARCHAR(32) NOT NULL CHECK (true_dialect IN ('baghdad', 'mosul', 'southern', 'middle_euphrates')),
    guessed_dialect VARCHAR(32) NOT NULL CHECK (guessed_dialect IN ('baghdad', 'mosul', 'southern', 'middle_euphrates')),
    is_correct BOOLEAN NOT NULL,
    hints_used INTEGER NOT NULL DEFAULT 0 CHECK (hints_used >= 0),
    response_time_ms INTEGER CHECK (response_time_ms IS NULL OR response_time_ms >= 0),
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (sample_id) REFERENCES samples (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_game_rounds_session
    ON game_rounds (session_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_game_rounds_sample
    ON game_rounds (sample_id);
