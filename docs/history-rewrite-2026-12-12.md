# History rewrite of 2026-12-12

Two large data files were removed from every commit, branch, tag and stash, and the repository was repacked:
`docs/design/configuration-knob-audit.json` (8.3 MB) and `docs/ssd-offload/data/glm53flash_survey5_router_trace.txt`
(4.8 MB). They are gitignored and kept on disk only. GitHub `master` was force-pushed; the commit before the rewrite
was `dd24fe83` (ggml 1.2.0 port), now `c6b7c3dc`.

Every commit made after 2026-10-08 (the first commit that added one of the files) has a new SHA. Code is unchanged:
each new commit has the old commit's tree minus those two files, and the same author, dates and message.

- **Commit references in the docs were updated** (223 in 36 files, each checked: the new commit has the old one's
  subject); the handoff notes outside git likewise (570 in 51 notes). **SHAs that are part of a name on disk were
  kept:** result directories (`build_mtp_results/2026-11-07-0c585d1-...`), file names and branch names were not
  renamed, so references to them keep the old SHA.
- **Old SHA -> new SHA:** `docs/history-rewrite-2026-12-12-sha-map.txt`, full SHAs, for every commit of the old
  `master` plus the old branch tips, detached worktree HEADs and the surviving stash entry. Use it for old SHAs in binary manifests, logs, bench JSON or result directories:
  `grep '^<old-prefix>' docs/history-rewrite-2026-12-12-sha-map.txt`.
- **Not mapped:** commits that existed only on branches never pushed, other than branch tips, have no record left, and
  neither do SHAs from before the earlier source-refactor rewrite. Hex strings that are binary or text hashes
  (SHA-256 of a binary, md5 of generated text) are not commits and were left alone. In total 302 hex tokens in the docs
  and handoffs stayed as they were for these reasons.
- **Branches:** all local branches were rewritten together, so they share master's new history; `git rev-list
  master..<branch>` is meaningful again for them. A clone made before the rewrite must reset or rebase onto the new
  `origin/master`, not merge it (a merge reintroduces the files).
- A pre-commit hook (`scripts/git-hooks/pre-commit`, enabled with `core.hooksPath`) refuses staged files over 1 MiB.
