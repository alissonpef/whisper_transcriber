# 0021. Llm Routing

Migrated from decision D-021.

## Context

Automatic routing can choose local or Gemini depending on privacy and availability.

## Decision

Apply clipboard policy, quota and consent before cloud calls; allow fallback before the first token.

## Consequences

A partial response is never continued by a different backend.
