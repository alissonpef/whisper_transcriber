# 0007. Windows Cuda Runtime

Migrated from decision D-007.

## Context

Some Windows hosts have CUDA libraries without a system CUDA Toolkit.

## Decision

Discover explicitly configured DLL directories as well as the host installation.

## Consequences

The application must retain a CPU fallback.
