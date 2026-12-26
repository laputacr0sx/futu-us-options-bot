# Contributing & Advanced Git Workflow

This repository uses a **trunk-based feature-branch workflow** backed by version-controlled Git hooks, Conventional Commits, `uv`, and Ruff.

## One-Time Local Setup

After cloning, run:

```bash
./scripts/setup-git-workflow.sh
```

This enables:
- **Version-controlled hooks** (`core.hooksPath = .githooks`)
- **Commit template** (`.gitmessage`)
- **Clean history ergonomics**: `pull.rebase`, `rebase.autoStash`, `rebase.autoSquash`, `fetch.prune`, `merge.conflictStyle = zdiff3`, `rerere.enabled`, and `push.autoSetupRemote`
- **Feature aliases**: `git feature`, `git fix`, `git fixup`, `git sync-main`, `git finish`, `git wt-add`, `git wt-list`, `git lg`

Set your personal identity if not configured globally:
```bash
git config user.name "Your Name"
git config user.email "you@example.com"
```

---

## Feature Development Lifecycle

### 1. Start a Feature Branch (or Parallel Worktree)
```bash
# Standard branch from main: creates feat/<slug>
git feature calendar-spread

# Bugfix branch: creates fix/<slug>
git fix strike-rounding

# Parallel isolated workspace (no stashing/switching needed):
git wt-add vix-feed     # creates ../wt-vix-feed on feat/vix-feed
git wt-list
```

Allowed branch prefixes (enforced by `.githooks/pre-commit`):
`feat/`, `fix/`, `refactor/`, `perf/`, `test/`, `docs/`, `chore/`, `ci/`, `build/`, `release/`, `hotfix/`.

### 2. Develop & Commit with Conventional Commits
Every commit runs `.githooks/pre-commit` (blocks direct `main` commits, secrets/DBs, verifies `uv.lock`, and runs `ruff check` + `ruff format --check` on staged `.py` files) and `.githooks/commit-msg`:

```bash
uv run ruff check --fix .
uv run ruff format .
git add -p
git commit -m "feat(strategy): add calendar spread support"
```

For iterative cleanups during feature work, use fixup commits + autosquash:
```bash
git fixup HEAD
git sync-main   # runs `git rebase -i --autosquash main`
```

### 3. Verify & Land on `main`
- **Pushing to a remote** automatically triggers `.githooks/pre-push` (`uv lock --check`, full `ruff check .`, `ruff format --check .`, and all `unittest` tests) and GitHub Actions (`.github/workflows/ci.yml`).
- **Merging locally** (preserving feature-branch topology):
  ```bash
  git finish    # switches to main, merges with --no-ff, deletes merged feature branch
  ```
- **Tagging a release** (annotated SemVer tags):
  ```bash
  git tag -a v0.3.0 -m "Release v0.3.0: calendar spreads"
  ```
