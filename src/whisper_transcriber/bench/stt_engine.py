"""Bench STT engine: same path as the v2 app (``FasterWhisperSTT`` + glossary +
post-processing), one clip = one segment.

Glossary modes (Section 6.1), all with the same ``style_prompt`` as the app (RF-07):

- ``none``: no terms;
- ``initial_prompt``: glossary terms appended to ``initial_prompt`` (comparison);
- ``hotwords``: terms in ``hotwords`` within the token budget, without aliases;
- ``hotwords+aliases``: app default (hotwords + aliases in post-processing).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from whisper_transcriber.config import EXAMPLE_GLOSSARY, SttSection
from whisper_transcriber.stt.base import RuntimeInfo, SttRequest
from whisper_transcriber.stt.faster_whisper_stt import FasterWhisperSTT
from whisper_transcriber.stt.glossary import Glossary, load_glossary
from whisper_transcriber.stt.postprocess import PostProcessor

GLOSSARY_MODES = ("none", "initial_prompt", "hotwords", "hotwords+aliases")


class SttEngine:
    def __init__(
        self,
        cfg: SttSection,
        glossary_mode: str,
        glossary_path: Path | None,
        *,
        language: str,
    ) -> None:
        if glossary_mode not in GLOSSARY_MODES:
            raise ValueError(f"invalid glossary_mode: {glossary_mode}")
        self.stt = FasterWhisperSTT(cfg)
        self.stt.load()
        glossary = load_glossary(glossary_path or EXAMPLE_GLOSSARY)
        style = cfg.style_prompt if language == "pt" else ""
        hotwords: str | None = None
        prompt = style
        if glossary_mode == "initial_prompt":
            prompt = f"{style} {', '.join(glossary.terms)}".strip()
        elif glossary_mode.startswith("hotwords"):
            budget = glossary.budget(cfg.glossary_token_budget, self.stt.count_tokens)
            hotwords = budget.hotwords
        self.request = SttRequest(language=language, hotwords=hotwords, initial_prompt=prompt)
        aliases = glossary if glossary_mode == "hotwords+aliases" else Glossary([])
        self.post = PostProcessor(cfg.hallucination_blocklist, aliases, style_prompt=style)

    @property
    def runtime(self) -> RuntimeInfo:
        return self.stt.runtime

    def transcribe(self, audio: NDArray[np.float32]) -> str:
        transcript = self.stt.transcribe(audio, self.request)
        return self.post.process(transcript, self.request, has_speech=True).text
