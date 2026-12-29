# Generated files

Use the [new file checklist](../skills/add-new-file/SKILL.md) when adding an
output. The paths below are relative to `src/PerfectHash/`.

1. Add the suffix, extension and initial EOF size to `VERB_FILE_WORK_TABLE`
   in `PerfectHashFileWork.h`. A new extension needs a `UNICODE_STRING` in
   `PerfectHashConstants.c`. Update `Chm01FileWork.c` for custom base names,
   directories or streams.
2. Keep each stream immediately after its owning file. Keep the Visual Studio
   project entries together and the context file entries together. Each file
   enum group uses a 64-bit bitmap. When it fills, start a new group with
   suffix `_2`, then `_3` and so on, preserving these ordering rules.
3. Implement the prepare and save callbacks in `Chm01FileWork*.c`. For an
   unused stage, define `PrepareXxxChm01` or `SaveXxxChm01` as `NULL` in
   `Chm01FileWork.h`.
4. Register new sources in `CMakeLists.txt`, `PerfectHash.vcxproj` and
   `PerfectHash.vcxproj.filters`. Update generated build files as needed.
5. Run `uv run ph dev lint` from the repository root to check ordering.
   Extend codegen tests to verify the output and compile it where applicable.
