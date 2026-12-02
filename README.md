<a id="readme-top"></a>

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
    <strong>Local Linux desktop voice-to-text popup powered by faster-whisper and llama.cpp for offline transcription and text refinement.</strong>
  </p>

  <p>
    <a href="#about-the-project">About</a>
    &middot;
    <a href="#built-with">Tech Stack</a>
    &middot;
    <a href="#getting-started">Getting Started</a>
    &middot;
    <a href="#usage">Usage</a>
    &middot;
    <a href="#project-structure">Project Structure</a>
  </p>
</div>

<!-- TABLE OF CONTENTS -->
<details>
  <summary><strong>Table of Contents</strong></summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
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
    <li><a href="#project-structure">Project Structure</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

---

## About The Project

Whisper Transcriber captures microphone audio via `sounddevice`, transcribes speech locally using `faster-whisper`, and optionally refines the output using a quantized local GGUF model (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`) via `llama-cpp-python` to remove filler words and fix punctuation.

A background hotkey daemon (`src/hotkey_daemon.py`) listens for a global shortcut and toggles a lightweight Tkinter/system-tray popup window via `SIGUSR1` signals, copying the final text to the system clipboard with `pyperclip`.

![Whisper Transcriber Popup](assets/image.png)

### Built With

- [![Python][python-shield]][python-url]
- [![faster-whisper][whisper-shield]][whisper-url]
- [![llama.cpp][llamacpp-shield]][llamacpp-url]
- [![Ruff][ruff-shield]][ruff-url]

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Getting Started

### Prerequisites

- Linux desktop (X11 or Wayland)
- Python 3.10+ and `uv`
- PortAudio (`libportaudio2`) and Tkinter (`python3-tk`)
- Optional: CUDA toolkit for GPU-accelerated inference

### Installation

```bash
git clone https://github.com/alissonpef/whisper_transcriber.git
cd whisper_transcriber

# Copy environment template
cp .env.example .env

# Install dependencies
uv sync --all-extras --dev
```

### Environment Variables

| Variable | Description | Required |
| :--- | :--- | :--- |
| `WHISPER_DEVICE` | Inference device (`cuda` or `cpu`) | No |
| `WHISPER_MODEL` | Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`) | No |
| `WHISPER_COMPUTE_TYPE` | Quantization precision (`float16`, `int8`, `float32`) | No |

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Usage

```bash
# Launch the popup directly
uv run python -m src

# Or run the global hotkey daemon
uv run python -m src.hotkey_daemon

# Lint and format check
uv run ruff check .
uv run ruff format . --check
```

Helper shell scripts are also provided in `scripts/` (`install.sh`, `run_daemon.sh`, `run_popup.sh`, `autostart.sh`, `send_signal.sh`, and `uninstall.sh`).

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Project Structure

```text
├── assets/                 # Application icon and UI screenshot
├── scripts/                # Linux install, daemon, popup, and autostart shell scripts
├── src/
│   ├── ui/                 # Tkinter popup window, behaviors, components, theme, and tray
│   ├── utils/              # Clipboard and PID lockfile helpers
│   ├── __main__.py         # Popup entrypoint
│   ├── audio_agent.py      # Microphone recording via sounddevice
│   ├── config.py           # Environment, paths, and hotkey configuration
│   ├── hotkey_daemon.py    # Global hotkey listener and SIGUSR1 dispatcher
│   ├── llm_agent.py        # Local GGUF text refinement via llama-cpp-python
│   ├── logger.py           # Logging configuration
│   ├── transcriber_popup.py# Application controller coordinating audio, Whisper, and LLM
│   └── transcription_agent.py # faster-whisper inference wrapper
├── .env.example            # Environment variables template
├── LICENSE                 # MIT License
├── pyproject.toml          # Dependencies and Ruff configuration
└── README.md               # Project documentation
```

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## Contributing

Contributions are welcome. Follow the workflow below:

1. Fork the project
2. Create your feature branch (`git checkout -b feature/your-feature`)
3. Run tests and linter checks to ensure everything passes
4. Commit your changes (`git commit -m 'feat: add xyz support'`)
5. Push to the branch (`git push origin feature/your-feature`)
6. Open a **Pull Request**

### Contributors

<a href="https://github.com/alissonpef/whisper_transcriber/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=alissonpef/whisper_transcriber" alt="Project Contributors" />
</a>

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## License

Distributed under the **MIT** License. See [`LICENSE`](LICENSE) for more information.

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
[python-shield]: https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[whisper-shield]: https://img.shields.io/badge/faster--whisper-1.0+-412991?style=for-the-badge
[whisper-url]: https://github.com/SYSTRAN/faster-whisper
[llamacpp-shield]: https://img.shields.io/badge/llama.cpp-Python-FF6F00?style=for-the-badge
[llamacpp-url]: https://github.com/abetlen/llama-cpp-python
[ruff-shield]: https://img.shields.io/badge/Linter-Ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black
[ruff-url]: https://docs.astral.sh/ruff/
