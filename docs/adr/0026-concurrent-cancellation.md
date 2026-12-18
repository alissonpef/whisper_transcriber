# 0026. Concurrent Cancellation

Migrated from decision D-026.

## Context

Delayed workers and concurrent model calls can overwrite newer sessions or contend for unsafe native state.

## Decision

Serialise local generation, clear failed capture startup, reject stale callbacks, and reschedule the Tk drain before running UI tasks.

## Consequences

Prompt prefill may delay the next local generation. Regression tests cover late callbacks and cancellation.
