# 0022. Streaming Speech

Migrated from decision D-022.

## Context

Starting an audio stream for each sentence causes audible gaps.

## Decision

Synthesize sentences into one output stream and check cancellation between playback blocks.

## Consequences

The text boundary parser accounts for PT-BR abbreviations, decimal points and technical identifiers.
