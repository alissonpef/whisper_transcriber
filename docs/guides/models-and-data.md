# Models and datasets

Base installation downloads Python dependencies from the lock. Models are cached separately. Keep model weights, personal audio, clipboard samples and history databases outside Git.

| Artifact | Source and terms |
| --- | --- |
| Default STT | [faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small), MIT. The runtime can select other faster-whisper sizes. |
| Default local LLM | [Qwen3.5-2B GGUF](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF). The catalog also includes Qwen2.5-1.5B-Instruct GGUF. Supply an existing GGUF path for offline use. |
| Default voice | [Faber medium voice card](https://huggingface.co/rhasspy/piper-voices/blob/main/pt/pt_BR/faber/medium/MODEL_CARD) records the dataset and training provenance. The dataset is CC0. Piper itself is GPL-3.0-or-later. |
| FLEURS | [Dataset card](https://huggingface.co/datasets/google/fleurs), CC BY 4.0. Attribute the source if redistributing samples. |
| Multilingual LibriSpeech | [Dataset card](https://huggingface.co/datasets/facebook/multilingual_librispeech), CC BY 4.0. Attribute the source if redistributing samples. |

Install the `tts` extra and run `uv run wt tts download` to cache the configured voice. The Whisper and GGUF loaders retrieve uncached models when needed. When running offline, point the configuration at already cached model files or an explicit GGUF path. The shipped Whisper and GGUF defaults resolve to pinned revisions. Set revision explicitly for a custom model. For benchmark comparisons, record the repository revision and filename or the SHA-256 of a local model alongside each result.

Install the `bench` dependency group to prepare public audio with `uv run poe bench prepare-datasets fleurs_ptbr mls_pt --n 200`. Use `uv run poe bench history --help` for the reproducible SQLite microbenchmark. Send new local output to the ignored `artifacts/benchmarks/` directory. Use the synthetic fixtures for fast tests and keep any recordings made with `uv run poe bench record-fixtures` under the ignored `data/` directory.

## English audio fixtures

The test corpus contains five English utterances with distinct technical vocabulary and two
background-noise controls. The manifest describes what is spoken. The application still tests
Brazilian Portuguese end to end through the opt-in Faber speech round trip.

The speech clips were generated with Piper 1.9.1 and the [LibriTTS-R English voice](https://huggingface.co/rhasspy/piper-voices/blob/614fc090ceb399b07c52e6c9e4c8cc6523a44b9f/en/en_US/libritts_r/medium/MODEL_CARD).
The model card lists [LibriTTS-R](https://www.openslr.org/141/) as the CC BY 4.0 dataset. The model
file used here has SHA-256
`10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195`.
Use the matching ONNX configuration file from the same revision. To regenerate the corpus,
run `uv run poe bench generate-fixtures --voice-path PATH_TO_MODEL --out OUTPUT_DIRECTORY`.
The generator writes mono 16 kHz PCM16 and uses a fixed seed for the noise controls.
