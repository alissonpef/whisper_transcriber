<a id="readme-top"></a>

<p align="right">
  <strong>English</strong> &middot; <a href="README.pt-BR.md">Português (BR)</a>
</p>

<!-- PROJECT SHIELDS -->
<div align="center">

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![License: MIT][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

</div>

<!-- PROJECT HEADER -->
<br />
<div align="center">
  <h1>Whisper Transcriber</h1>

  <p>
    <strong>Local-first voice dictation and assistant for Linux, Windows, and macOS — transcribes speech with Whisper, answers questions with a local LLM (or optional Gemini), and speaks with Piper TTS, with a glossary for Brazilian Portuguese and technical terms.</strong>
  </p>

  <p>
    <a href="#about-the-project">About</a>
    &middot;
    <a href="#demo">Demo</a>
    &middot;
    <a href="#tech-stack">Tech Stack</a>
    &middot;
    <a href="#getting-started">Getting Started</a>
    &middot;
    <a href="#usage">Usage</a>
    &middot;
    <a href="#project-structure">Structure</a>
  </p>

  <br />

  <!-- DEMO SLIDESHOW -->
  <p>
    <img src="docs/guides/images/demo-slideshow.gif" alt="Slideshow showing Whisper Transcriber in action: dictation, Ask mode, rewrite, SQLite history, and settings" width="820" />
  </p>
  <p>
    <sub>Real-time dictation &middot; Ask mode (local LLM / Gemini) &middot; Rewrite with Undo &middot; SQLite history (FTS5) &middot; Unified settings</sub>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary><strong>Table of Contents</strong></summary>
  <ol>
    <li>
      <a href="#about-the-project">About the Project</a>
      <ul>
        <li><a href="#demo">Feature Demo</a></li>
        <li><a href="#tech-stack">Tech Stack</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
        <li><a href="#environment-variables">Environment Variables</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#configuration-and-privacy">Configuration and Privacy</a></li>
    <li><a href="#development">Development</a></li>
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

---

## About the Project

**Whisper Transcriber** turns speech into text directly inside the focused application and answers spoken questions with a **local-first** workflow. Transcription runs locally via `faster-whisper` (CTranslate2) with glossary post-processing (`hotwords.txt`) tuned for Brazilian Portuguese and technical vocabulary. Spoken questions (**Ask mode**) and rewrites run on a local GGUF model (`Qwen3.5-2B` via `llama-cpp-python` by default) or optionally fall back to Gemini in the cloud — and can speak answers aloud through **Piper TTS**.

Under the hood, `runtime.py` serves as the composition root: it loads typed TOML configuration, selects the OS-specific adapters (clipboard, text injection, global hotkeys, notifications, autostart, and authenticated IPC over Unix sockets or Windows named pipes), and coordinates the session controller with safe cancellation and a Tkinter UI kept off the networking thread. History is stored locally in **SQLite** with **FTS5** search (or an accent-insensitive `LIKE` fallback) and per-session Incognito mode.

<a id="demo"></a>

### Feature Demo

Click any screenshot below to view it at full size:

| Real-time dictation | Ask mode (voice answers) |
| :---: | :---: |
| [![Popup in dictation mode](docs/guides/images/popup.png)](docs/guides/images/popup.png)<br /><sub>Live waveform capture, PT-BR glossary, and automatic paste</sub> | [![Popup in Ask mode](docs/guides/images/popup-ask.png)](docs/guides/images/popup-ask.png)<br /><sub>Offline local LLM or Gemini response with optional Piper speech</sub> |

| Rewrite with Undo | Local history (SQLite + FTS5) |
| :---: | :---: |
| [![Popup after rewrite](docs/guides/images/popup-rewrite.png)](docs/guides/images/popup-rewrite.png)<br /><sub>Refined dictation with live model switching and an Undo button</sub> | [![History window](docs/guides/images/history.png)](docs/guides/images/history.png)<br /><sub>Incremental accent-insensitive search, 1-click copy, and delete</sub> |

<details>
  <summary><strong>View Settings window</strong></summary>
  <br />
  <div align="center">
    <img src="docs/guides/images/settings.png" alt="Whisper Transcriber settings window" width="600" />
    <p><sub>Whisper and LLM model selection, microphone, output mode, voice replies, Gemini quotas, and global shortcuts.</sub></p>
  </div>
</details>

<a id="tech-stack"></a>

### Tech Stack

- [![Python][python-shield]][python-url]
- [![uv][uv-shield]][uv-url]
- [![Faster Whisper][whisper-shield]][whisper-url]
- [![SQLite][sqlite-shield]][sqlite-url]
- [![Ruff][ruff-shield]][ruff-url]
- [![MyPy][mypy-shield]][mypy-url]
- [![pytest][pytest-shield]][pytest-url]

Core libraries and optional integrations: `ctranslate2`, `sounddevice`, `numpy`, `pillow`, `pynput`, `pystray`, `pyperclip`, `llama-cpp-python` (local LLM), `piper-tts` (offline TTS, GPL-3.0-or-later), and `google-genai` (optional cloud Gemini).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Getting Started

<a id="prerequisites"></a>

### Prerequisites

- **Python 3.12** managed with [uv](https://docs.astral.sh/uv/).
- **Operating system:** Linux (X11 or Wayland), Windows 11 x64, or macOS 14+ on Apple Silicon *(macOS support is experimental and has not yet been manually validated on hardware)*.
- **Microphone** for dictation and **speaker/headphones** for spoken replies.
- **CPU** is supported by default; **GPU** acceleration depends on the installed backend and driver.

<a id="installation"></a>

### Installation

```bash
git clone https://github.com/alissonpef/whisper_transcriber.git
cd whisper_transcriber

# Install dependencies pinned by the lockfile
uv sync --locked

# Diagnose environment, audio, models, and OS backends
uv run wt doctor
```

> **Windows:** use `uv run wt`, because `wt` on `PATH` may resolve to Windows Terminal. For desktop dependencies, OS installers, and optional GPU wheels (CUDA/Metal), see the [desktop setup guide](docs/guides/desktop-setup.md).

Optional features (extras):

```bash
# Offline text-to-speech with Piper TTS (pt_BR-faber-medium)
uv sync --locked --extra tts
uv run wt tts download

# Local LLM (llama.cpp) and/or cloud Gemini
uv sync --locked --extra llm --extra cloud --extra tts
```

To keep multiple extras installed, pass them together in the same `uv sync` command. To install a CUDA- or Metal-enabled `llama-cpp-python` wheel, follow the [desktop setup guide](docs/guides/desktop-setup.md).

<a id="environment-variables"></a>

### Environment Variables

The application reads variables directly from the process environment (it does not auto-load `.env`). [`.env.example`](.env.example) documents all supported options:

| Variable | Description | Required |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | Primary API key to enable Gemini (requires `--extra cloud`). | No |
| `GOOGLE_API_KEY` / `GEMINI_API_KEYS` / `GEMINI_API_KEY_1` | Optional extra keys for Gemini quota rotation. | No |
| `WHISPER_MODEL` / `WHISPER_DEVICE` / `WHISPER_COMPUTE_TYPE` | Overrides `[stt]` settings (legacy compatibility). | No |
| `HF_HOME` / `HF_HUB_CACHE` / `HF_HUB_OFFLINE` | Controls Hugging Face cache directory and offline mode. | No |
| `HF_HUB_DISABLE_TELEMETRY` | Disables Hugging Face Hub telemetry. | No |
| `WT_CUDA_DLL_DIRS` / `WT_LLAMA_PATH` | Used only by opt-in GPU integration tests. | No |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Usage

```bash
# Launch the tray/popup application
uv run wt run

# Run 100% offline using cached models
uv run wt run --offline

# JSON diagnostics, configuration, and logs
uv run wt doctor --json
uv run wt config init
uv run wt config path
uv run wt logs --tail 50
uv run wt --help
```

### Default shortcuts

| Action | Default shortcut | Result |
| :--- | :--- | :--- |
| **Dictate** | `Ctrl+Alt+Space` | Starts or stops dictation and pastes text into the focused app. |
| **Ask** | `Ctrl+Alt+P` | Records a question and generates a written reply (and spoken, if enabled). |
| **Ask with clipboard** | `Ctrl+Alt+C` | Includes the current clipboard contents in the question context. |
| **Cancel** | `Esc` (in popup) | Cancels recording or interrupts generation and speech. |
| **History** | `Ctrl+H` | Opens the local history window (SQLite + FTS5). |

The mode selector at the top of the popup controls the **Record** button. Settings take effect on restart — except the rewrite model, which can be switched live. If the focused window cannot accept pasted text, the app copies it to the clipboard and shows a notification.

### External triggers, history, and autostart

```bash
# Trigger via OS-level shortcuts (authenticated IPC)
uv run wt trigger dictate
uv run wt trigger ask
uv run wt trigger ask-clipboard
uv run wt trigger cancel
uv run wt trigger ping

# Search, list, and delete history entries
uv run wt history --help

# Validate the technical glossary
uv run wt glossary check

# Manage automatic startup at login
uv run wt autostart enable
uv run wt autostart status
uv run wt autostart disable
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Configuration and Privacy

- Default values and valid options are documented in [`configs/config.example.toml`](configs/config.example.toml).
- Copy [`configs/hotwords.example.txt`](configs/hotwords.example.txt) to the directory shown by `uv run wt config path` as `hotwords.txt`, and validate it with `uv run wt glossary check`.
- Captured audio stays strictly in memory during use.
- History is stored in **local SQLite** and logs **exclude transcribed text** by default. *Incognito* mode prevents subsequent sessions from being saved to history.
- The default policy prevents sending clipboard contents to Gemini. When enabling cloud mode, review the [Gemini Terms of Service](https://aistudio.google.com/docs/terms) before sending sensitive data.
- **Default models:** Whisper (Hugging Face conversions), local `Qwen3.5-2B GGUF` LLM, and Piper voice `pt_BR-faber-medium`. See [model and dataset sources](docs/guides/models-and-data.md) for licenses, downloads, and offline usage.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Development

```bash
uv sync --locked
uv run poe format
uv run poe check

# Pre-commit and commit-msg hooks
uvx pre-commit install --hook-type pre-commit --hook-type commit-msg
uvx pre-commit run --all-files
```

Individual `poe` tasks are `lint`, `typecheck`, `test`, and `audit` (`vulture`, `deptry`, `pip-audit`). The default suite skips model downloads, GPU, live desktop, and legacy tests; run them explicitly on a compatible host (e.g., `uv run pytest -m "slow and not gpu"` after installing `--extra tts`).

For benchmarks:

```bash
uv sync --locked --group bench
uv run poe bench --help
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Project Structure

```text
├── src/whisper_transcriber/   # CLI, OS backends, audio/STT/LLM/TTS pipelines, history, and UI
│   ├── audio/                 # Capture, endpointing, segmentation, and playback
│   ├── bench/                 # Benchmark tooling (not imported by the app)
│   ├── desktop/               # Ports and adapters for Linux, Windows, and macOS
│   ├── history/               # SQLite storage and FTS5/LIKE search
│   ├── llm/                   # Local/Gemini routing, privacy, prompts, and quotas
│   ├── pipelines/             # Dictation and Ask workflows
│   ├── stt/                   # faster-whisper, glossary, and post-processing
│   ├── tts/                   # Piper TTS integration
│   └── ui/                    # Popup, History, Settings, theme, and tray
├── tests/                     # Unit tests, integration tests, fixtures, and legacy v1 snapshot
├── configs/                   # config.example.toml and hotwords.example.txt
├── scripts/                   # Per-OS install and launch scripts
├── docs/                      # Architecture, ADRs, and setup/model guides
│   └── guides/images/         # Demo screenshots and slideshow GIF
├── .env.example               # Sample environment variables
├── SECURITY.md                # Security reporting policy
├── THIRD_PARTY_LICENSES.md    # Third-party copyleft dependency licenses
├── LICENSE                    # MIT License
├── README.md                  # Project documentation (English)
└── README.pt-BR.md            # Project documentation (Brazilian Portuguese)
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Contributing

Contributions are welcome! Follow the workflow below:

1. Fork the project
2. Create your feature branch (`git checkout -b feature/your-feature`)
3. Run `uv run poe check` to verify lint, type checks, tests, and audit pass
4. Commit your changes in English (`git commit -m 'feat: add xyz support'`)
5. Push to the branch (`git push origin feature/your-feature`)
6. Open a **Pull Request**

### Contributors

<a href="https://github.com/alissonpef/whisper_transcriber/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=alissonpef/whisper_transcriber" alt="Project contributors" />
</a>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## License

The project source code is distributed under the **MIT** license. See [`LICENSE`](LICENSE) for details.

> **Note on optional dependencies:** **Piper TTS** is licensed under **GPL-3.0-or-later**. Review distribution obligations before bundling it with the application. Models and datasets follow their own terms — see [model and dataset sources](docs/guides/models-and-data.md) and the [security policy](SECURITY.md).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Contact

**Álisson Pereira Ferreira**

- Email: [alissonpef@gmail.com](mailto:alissonpef@gmail.com)
- LinkedIn: [linkedin.com/in/alisson-pereira-ferreira](https://www.linkedin.com/in/alisson-pereira-ferreira/)
- GitHub: [@alissonpef](https://github.com/alissonpef)

Repository: [https://github.com/alissonpef/whisper_transcriber](https://github.com/alissonpef/whisper_transcriber)

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

Made with ❤️ by **Alisson Pereira**.

<!-- MARKDOWN SHIELDS & URL REFERENCES -->

[contributors-shield]: https://img.shields.io/github/contributors/alissonpef/whisper_transcriber.svg?style=for-the-badge
[contributors-url]: https://github.com/alissonpef/whisper_transcriber/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/alissonpef/whisper_transcriber.svg?style=for-the-badge
[forks-url]: https://github.com/alissonpef/whisper_transcriber/network/members
[stars-shield]: https://img.shields.io/github/stars/alissonpef/whisper_transcriber.svg?style=for-the-badge
[stars-url]: https://github.com/alissonpef/whisper_transcriber/stargazers
[issues-shield]: https://img.shields.io/github/issues/alissonpef/whisper_transcriber.svg?style=for-the-badge
[issues-url]: https://github.com/alissonpef/whisper_transcriber/issues
[license-shield]: https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge
[license-url]: LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://www.linkedin.com/in/alisson-pereira-ferreira/
[python-shield]: https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[uv-shield]: https://img.shields.io/badge/uv-package%20manager-DE5FE9?style=for-the-badge&logo=uv&logoColor=white
[uv-url]: https://docs.astral.sh/uv/
[whisper-shield]: https://img.shields.io/badge/STT-faster--whisper-10A37F?style=for-the-badge
[whisper-url]: https://github.com/SYSTRAN/faster-whisper
[sqlite-shield]: https://img.shields.io/badge/SQLite-FTS5-003B57?style=for-the-badge&logo=sqlite&logoColor=white
[sqlite-url]: https://www.sqlite.org/
[ruff-shield]: https://img.shields.io/badge/Linter-Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black
[ruff-url]: https://docs.astral.sh/ruff/
[mypy-shield]: https://img.shields.io/badge/Types-MyPy-2A6DB2?style=for-the-badge
[mypy-url]: https://mypy-lang.org/
[pytest-shield]: https://img.shields.io/badge/Tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white
[pytest-url]: https://docs.pytest.org/
