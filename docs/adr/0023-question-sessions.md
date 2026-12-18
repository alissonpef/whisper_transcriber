# 0023. Question Sessions

Migrated from decision D-023.

## Context

People expect a question to include the clipboard at the moment they use the shortcut.

## Decision

Capture context at trigger time. Keep begin/end when truncating and discard stale session results.

## Consequences

Cancellation and complete-only history preserve current results. The Windows launcher must resolve outside the Windows Terminal alias.
