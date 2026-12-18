# 0015. Hotkey Rollout

Migrated from decision D-015.

## Context

Initial runtime migration supported only dictation and cancellation.

## Decision

Add hotkeys incrementally through one session controller.

## Consequences

Subsequent Ask bindings use the same controller and IPC.
