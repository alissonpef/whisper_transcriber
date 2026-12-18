# 0013. Shared Platform Backends

Migrated from decision D-013.

## Context

Several operating systems can use the same clipboard and keyboard adapters.

## Decision

Share the relevant fallback implementations across OS adapters.

## Consequences

Platform selection remains in the factory and host APIs stay optional.
