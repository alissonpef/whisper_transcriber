# 0025. Session Observability

Migrated from decision D-025.

## Context

Session diagnosis needs durations and selected backends without transcript exposure.

## Decision

Log aggregate counters only. Prefer FTS5 for history search and document the slower LIKE fallback.

## Consequences

Benchmark reports must include search mode and avoid content logging.
