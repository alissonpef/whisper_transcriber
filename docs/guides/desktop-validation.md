# Validate a desktop installation

Use a non-sensitive text editor and a test microphone. Start the application, run `uv run wt doctor`, and review `uv run wt logs --tail 200` after each scenario.

- Dictate a short sentence containing a glossary term. Verify the end of the sentence and the paste target, then confirm the previous clipboard is restored. On Windows, also check that private output stays out of Win+V.
- Repeat with an unavailable paste target, such as an elevated Windows application or a Wayland compositor without synthetic paste. The transcript should remain in the clipboard and the app should notify you.
- Issue an Ask request and cancel during generation and during speech. Check that a new request is unaffected by the previous worker.
- With cloud clipboard disabled, confirm that Ask with clipboard uses the local backend when one is available. Test cloud behavior with generated fixture data and an explicitly authorized account.
- Turn on incognito and dictate. Verify that the entry is absent from history. Check that a non-incognito entry can be searched, copied and removed.
- If validating login startup, enable it, restart the desktop session, verify the instance with `uv run wt trigger ping`, and disable it when done. Windows should launch without a console window.
- On macOS, verify behavior with and without Accessibility permission. Report permissions and backend readiness from doctor, and record actual hardware results separately from simulated tests.

Use `uv run poe bench --help` to reproduce latency and accuracy measurements locally. Remove any transcript, clipboard and credential data from logs before sharing them.
