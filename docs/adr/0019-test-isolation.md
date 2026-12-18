# 0019. Test Isolation

Migrated from decision D-019.

## Context

Real cache downloads are expensive and IPC is per user on Windows.

## Decision

Give tests temporary app directories and unique IPC endpoints; share only explicitly selected test model caches.

## Consequences

Tests must not invoke real user endpoints or persist test transcripts in the user's database.
