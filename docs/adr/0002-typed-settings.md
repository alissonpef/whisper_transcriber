# 0002. Typed Settings

Migrated from decision D-002.

## Context

Settings need validation without coupling desktop startup to another framework.

## Decision

Use dataclasses, TOML, and explicit validation.

## Consequences

Settings changes require updating the schema, example and tests together.
