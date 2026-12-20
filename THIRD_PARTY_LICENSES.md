# Third-Party Licenses

`whisper-transcriber` is licensed under the [MIT License](LICENSE). This file documents copyleft third-party dependencies used by the project and how they relate to the MIT license.

## Optional Dependencies (Not Installed in Core)

| Package | Version Constraint | License | Scope & Isolation |
| --- | --- | --- | --- |
| `piper-tts` | `>=1.9.1,<2` | `GPL-3.0-or-later` | Optional `tts` extra (`uv sync --extra tts`). Not included in core installs or required for dictation/history. Loaded lazily only when text-to-speech is enabled and installed. |

Because `piper-tts` is licensed under `GPL-3.0-or-later`, any redistribution that bundles or ships the `tts` extra installed alongside this project must comply with the GPL-3.0-or-later terms for the combined distribution. Users who install only the core package do not install `piper-tts`.

## Core Runtime LGPL Dependencies

| Package | Version Constraint | License | Platform & Usage |
| --- | --- | --- | --- |
| `pynput` | `>=1.8` | `LGPLv3` | Core dependency used dynamically as an unmodified external Python library for global hotkey and keystroke fallbacks. |
| `pystray` | `>=0.19.5` | `LGPLv3` | Core dependency (`sys_platform != 'darwin'`) used dynamically as an unmodified external Python library for the system tray icon on Linux and Windows. |

Both `pynput` and `pystray` are imported unmodified as separate Python packages at runtime, preserving LGPLv3 compliance (users can inspect, replace, or upgrade those packages independently in their environment) while keeping `whisper-transcriber`'s own source code under the MIT License.
