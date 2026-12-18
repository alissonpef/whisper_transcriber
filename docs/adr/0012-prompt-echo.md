# 0012. Prompt Echo

Migrated from decision D-012.

## Context

The recognizer can echo glossary hints when the signal contains no speech.

## Decision

Reject known prompt echo and classify silence before producing text.

## Consequences

Regression fixtures include both quiet and noisy silence.
