# 0027. Dynamic Settings

Migrated from decision D-027.

## Context

Users need to change microphones, shortcuts and model selection through the UI.

## Decision

Discover local models and devices off the Tk thread, write settings atomically, and apply live rewrite selection with consent for Gemini.

## Consequences

Most changes require restart. Provider keys stay in the environment, and offline mode disables cloud discovery.
