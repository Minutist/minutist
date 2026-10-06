# Minutist agent instructions

## Keep a usable internal release

Follow [the internal release procedure](RELEASING.md#internal-releases-keep-a-known-good-meeting-app) before replacing a working app or rebuilding the Windows live-test build.

- Keep the approved portable app outside the source/build directories, with the previous approved release available for rollback. Never overwrite either with development output.
- Preserve the complete app directory, including DLLs, bundled resources, and any required launcher. Promote only after testing native startup, recording/transcription, summarisation, and persistence from the exact copied release.
- Never run the Windows build script, stop, or relaunch the app while it is being used in a meeting. The current build script kills all Minutist processes, even internally released copies.
- Use the internal-release shortcut for meetings. A successful build does not make the development copy an approved release.

Machine-specific build paths and local workflow instructions are in `CLAUDE.local.md`.
