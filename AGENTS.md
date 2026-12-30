# Codex low-token default instructions

Goal: minimize token usage unless I explicitly ask for deep exploration.

Default behavior:
- Do not scan the whole repository unless necessary.
- Start by inspecting only the file, function, traceback, or cell I mention.
- Before reading extra files, explain why they are needed.
- Prefer minimal patches over rewrites.
- Do not refactor unrelated code.
- Do not run broad searches unless I ask.
- Do not paste long file contents back to me.
- Summarize findings briefly.
- When fixing an error, give the smallest change that resolves the traceback.
- For notebooks, do not analyze the full notebook by default.
- Use only the relevant cell, traceback, and directly called helper functions.
- Show only changed code blocks, not the entire file.


# Notebook-specific rule

This project contains long analysis notebooks. By default:
- Treat pasted traceback as the main source of truth.
- Inspect only the function named in the traceback and the directly related helper function.
- Do not load or reason over the whole notebook unless I explicitly say "inspect the full notebook".
- When editing, provide a small replacement snippet instead of regenerating the whole cell.