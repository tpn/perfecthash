-- Copyright (c) 2026 Trent Nelson
-- SPDX-License-Identifier: Apache-2.0

CREATE TABLE IF NOT EXISTS challenges (
    nonce TEXT PRIMARY KEY,
    expires_at_ms INTEGER NOT NULL,
    consumed INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS challenge_expiry ON challenges (expires_at_ms);

-- Prefixes distinguish an IP digest from a GitHub numeric ID.
CREATE TABLE IF NOT EXISTS quota_events (
    subject TEXT NOT NULL,
    at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS subject_time ON quota_events (subject, at_ms);
CREATE INDEX IF NOT EXISTS quota_expiry ON quota_events (at_ms);

CREATE TABLE IF NOT EXISTS pull_requests (
    user_id INTEGER NOT NULL,
    device_slug TEXT NOT NULL,
    branch TEXT NOT NULL UNIQUE,
    pr_number INTEGER,
    tip_sha TEXT,
    pending_sha TEXT,
    lease TEXT,
    lease_until_ms INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (user_id, device_slug)
);
