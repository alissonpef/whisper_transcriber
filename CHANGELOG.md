# Changelog

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Add a shared local and CI verification command for Python 3.12.
- Document project architecture, operations, and security reporting.

### Changed

- Standardize the repository layout, dependency groups, and development configuration.
- Use a smaller English audio corpus for test fixtures and keep corpus generation reproducible.
- Pin supplied Whisper and GGUF model revisions.

### Fixed

- Make the voice download command tests independent of the optional Piper installation.
- Bound voice downloads with a configurable timeout.
- Reduce normalization work in SQLite fallback searches.
