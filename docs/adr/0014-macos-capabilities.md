# 0014. Macos Capabilities

Migrated from decision D-014.

## Context

Initial macOS support could reliably provide clipboard even where paste permissions were unavailable.

## Decision

Use clipboard fallback and treat macOS as experimental until hardware qualification.

## Consequences

Later phases add native support while preserving the fallback.
