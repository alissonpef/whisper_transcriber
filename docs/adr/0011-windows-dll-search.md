# 0011. Windows Dll Search

Migrated from decision D-011.

## Context

The Python process and child/runtime loaders may use different DLL search mechanisms.

## Decision

Configure the DLL search directory and ensure the required subprocess environment can find it.

## Consequences

Keep these changes limited to explicit configured paths.
