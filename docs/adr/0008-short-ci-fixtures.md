# 0008. Short Ci Fixtures

Migrated from decision D-008.

## Context

Short phrases can be ambiguous in real Whisper model tests.

## Decision

Use small but complete phrases and independent silence clips.

## Consequences

Fixture tests remain small; real model coverage stays opt-in.
