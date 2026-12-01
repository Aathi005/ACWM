description: Inspect ACWM repo status, git diff, and scientific integrity
1. Run `git status` and inspect modified/untracked files.
2. Check that `.env`, datasets, and vector indexes are untracked.
3. Verify no paper-reported benchmark scores (84.6%, 43.6%, 1038 tokens) are hardcoded as measured outputs.
4. Report status concisely without modifying any files.
