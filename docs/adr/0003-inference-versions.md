# 0003. Inference Versions

Migrated from decision D-003.

## Context

Binary runtime compatibility differs across OS and accelerator.

## Decision

Resolve the supported CTranslate2 and ONNX Runtime builds through the uv lock.

## Consequences

Revalidate CPU and GPU inference when updating the lock.
