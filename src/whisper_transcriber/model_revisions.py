"""Known upstream revisions for the bundled model catalog."""

from types import MappingProxyType

WHISPER_REVISIONS = MappingProxyType(
    {
        "tiny": "d90ca5fe260221311c53c58e660288d3deb8d356",
        "base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
        "small": "536b0662742c02347bc0e980a01041f333bce120",
        "medium": "08e178d48790749d25932bbc082711ddcfdfbc4f",
        "large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
        "large-v3-turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        "turbo": "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
        "distil-large-v3": "c3058b475261292e64a0412df1d2681c06260fab",
    }
)

GGUF_REVISIONS = MappingProxyType(
    {
        "unsloth/Qwen3.5-2B-GGUF": "f6d5376be1edb4d416d56da11e5397a961aca8ae",
        "unsloth/Qwen3.5-4B-GGUF": "e87f176479d0855a907a41277aca2f8ee7a09523",
        "Qwen/Qwen2.5-1.5B-Instruct-GGUF": "91cad51170dc346986eccefdc2dd33a9da36ead9",
    }
)
