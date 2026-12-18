# 0004. Linux Runtime Directory

Migrated from decision D-004.

## Context

The IPC socket must have a short, private runtime path.

## Decision

Prefer an appropriate XDG runtime directory and use a private fallback.

## Consequences

Socket paths and files must be checked on Linux.
