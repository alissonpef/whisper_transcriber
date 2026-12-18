# Desktop setup

Use `uv sync --locked` for the base installation. Close the running app before changing its dependencies or keyboard bindings.

## Linux

Install PortAudio and desktop notification support. On Debian and Ubuntu the packages are `libportaudio2` and `libnotify-bin`. X11 paste and clipboard use `xdotool` and `xclip`. Wayland clipboard uses `wl-clipboard`, and wlroots paste can use `wtype`.

`bash scripts/install.sh` configures supported GNOME bindings. In KDE, Hyprland or Sway, bind the absolute path to the virtual environment's `wt` launcher followed by `trigger dictate`. Set the platform hotkey backend to external when the desktop owns the shortcuts. GNOME and KDE may use the clipboard fallback when synthetic paste is unavailable.

## Windows

Run `powershell -File scripts/install.ps1` from the checkout. Optional `-LlamaCuda` selects the CUDA wheel. The NVIDIA STT backend requires the CUDA 12 cuBLAS DLLs. Install the CUDA runtime or specify the directories in `stt.cuda_dll_dirs`. A standard-integrity app cannot paste into an elevated window. The app falls back to the clipboard.

## macOS

Run `bash scripts/install-macos.sh`. Grant **Accessibility**, **Input Monitoring** and **Microphone** permissions to the application hosting the process, such as Terminal. The Tk popup is available without a system tray icon. Use `uv run wt doctor` to check permissions and model selection.

## Optional local LLM and voice

`uv sync --locked --extra llm` can build llama-cpp-python from source and requires a C/C++ toolchain. Use the upstream [wheel instructions](https://github.com/abetlen/llama-cpp-python) for a suitable CUDA or Metal wheel. Match the installed version to `uv.lock`. If installing a wheel manually, use `uv sync --locked --inexact` to preserve it and document the chosen index and version with your test results. The `tts` extra uses Piper. Install a voice with `uv run wt tts download`.

Run `uv run wt doctor` after installation, then verify dictation in a normal text editor and inspect `uv run wt logs --tail 50` for backend decisions and session timings. Check autostart status after enabling login startup and use `uv run wt autostart disable` to remove it.
