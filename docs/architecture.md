# Architecture

The CLI starts the desktop application or sends a command to the running instance. `runtime.py` is the composition root. It reads typed settings, selects OS implementations, and assembles the application controller and UI.

```mermaid
flowchart LR
    run["wt run"] --> runtime["Runtime composition"]
    config["Typed settings and OS paths"] --> runtime
    runtime --> controller["Session controller"]
    trigger["External shortcut via wt trigger"] --> ipc["Authenticated local IPC"]
    ipc --> controller
    native["Native shortcut or popup"] --> controller

    controller --> audio["Microphone capture and endpointing"]
    audio --> stt["Whisper and glossary"]
    stt --> dictate["Dictation"]
    dictate --> paste["Paste or clipboard fallback"]
    dictate --> history["Local SQLite history"]

    stt --> ask["Ask"]
    ask --> policy["Backend choice and cloud policy"]
    popup["Popup rewrite"] --> policy
    policy --> llama["Local llama.cpp"]
    policy --> gemini["Optional Gemini"]
    llama --> display["Streamed text"]
    gemini --> display
    display --> piper["Optional Piper speech for Ask"]
    display -->|completed Ask| history

    runtime -. selects .-> native
    runtime -. selects .-> paste
```

## Runtime boundaries

- `config.py` owns typed settings and validates TOML. `paths.py` selects OS locations. `config_edit.py` validates a candidate before replacing settings atomically.
- `audio/`, `stt/` and `pipelines/` handle capture, voice activity detection, segmentation, transcription, glossary correction and question flow. They accept explicit backend dependencies. Cancellation prevents old workers from overwriting current UI state.
- `llm/` owns backend selection, cloud consent, secret filtering and quota handling. The local model serializes generation. Fallback is possible before the first token.
- `desktop/` adapts clipboard, hotkeys, paste, notification and autostart to the OS. Desktop ports are defined separately from their platform implementations. `ipc.py` uses a Unix socket or a Windows named pipe with authenticated messages.
- `history/` manages the local SQLite store and migrations. FTS5 serves indexed text search when available. `ui/` owns rendering and UI-thread scheduling. It never performs network calls on the Tk thread.
- The benchmark subpackage can exercise runtime modules. The application does not import benchmarks. The legacy snapshot is an immutable fixture for behavior characterization.

Keep platform imports at the OS boundary. Put composition in runtime, validate external inputs at entry points, and keep dependency cycles out of application code. Tests use real OS adapters only when they have access to the corresponding platform.
