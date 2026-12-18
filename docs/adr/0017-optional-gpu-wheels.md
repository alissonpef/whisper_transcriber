# 0017. Optional Gpu Wheels

Migrated from decision D-017.

## Context

A locally installed accelerator wheel may come from an index outside the base dependency lock.

## Decision

Keep base installation locked. Document separately how to install and preserve an external wheel using locked inexact sync when necessary.

## Consequences

Manual GPU wheels require recording their package version, source and test result.
