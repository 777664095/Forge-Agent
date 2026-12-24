# Architecture Notes

## SQLite Storage
- Uses `aiosqlite` in WAL mode with foreign keys enabled.
- `messages.parent_id` links each message to its predecessor so branching/rewind can be added without schema migration.
- `tool_executions` records tool arguments, status, duration, and output previews for debugging and replay.

## Search/Replace File Editing
- `edit_file` requires `old_text` to match exactly once in the target file.
- Zero or multiple matches return line-numbered diagnostics instead of silently modifying the first occurrence.
- A unified diff is computed prior to execution and presented in the approval flow.
