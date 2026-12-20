# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Add a shared local and CI verification command for Python 3.12.
- Document project architecture, operations, and security reporting.
- Add `THIRD_PARTY_LICENSES.md` disclosing optional GPL (`piper-tts`) and core LGPL (`pynput`, `pystray`) dependencies.
- Add package docstrings for `tts` and `bench`, and document installer environment variables in `.env.example`.

### Changed

- Standardize the repository layout, dependency groups, and development configuration.
- Use a smaller English audio corpus for test fixtures and keep corpus generation reproducible.
- Pin supplied Whisper and GGUF model revisions.
- Tighten Ruff `per-file-ignores` for `tests/` and refactor flagged tests.
- Split oversized modules (`app`, `config`, `runtime`, `cli`, `ui/popup_window`, `ui/settings_window`) and large test modules into focused units under 500 lines.
- Translate remaining Portuguese comments in configs, scripts, SQL schema, source files, and tests to English, keeping `README.md` in PT-BR.
- Remove stale references to missing `AGENTS.md` and `CLAUDE.md` files from `README.md`.

### Fixed

- Guard Windows-only `ctypes` APIs with `sys.platform == "win32"` checks so `mypy` passes on Linux and macOS.
- Break the `TYPE_CHECKING` import cycle between `desktop/base.py` and `desktop/injector.py` using the `TextInjector` protocol.
- Set the executable bit on `scripts/install-macos.sh` and normalize tracked CRLF files to LF.
- Make the voice download command tests independent of the optional Piper installation.
- Bound voice downloads with a configurable timeout.
- Reduce normalization work in SQLite fallback searches.
