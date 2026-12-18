# 0018. Fast Gnome Trigger

Migrated from decision D-018.

## Context

Launching Python for every GNOME hotkey adds cold-start latency.

## Decision

Use a POSIX fast signal only after verifying the target is the active application, with IPC as fallback.

## Consequences

The dispatch remains specific to Linux and supported actions.
