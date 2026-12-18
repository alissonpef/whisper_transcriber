# 0009. Backend Fakes

Migrated from decision D-009.

## Context

Deterministic tests should not require a real microphone or desktop.

## Decision

Inject fake device APIs through the same backend boundaries.

## Consequences

Real platform tests remain available with platform markers.
