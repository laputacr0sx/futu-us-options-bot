#!/usr/bin/env bash
set -euo pipefail

repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"

chmod +x .githooks/pre-commit .githooks/commit-msg .githooks/pre-push scripts/setup-git-workflow.sh

# Enable version-controlled hooks and Conventional Commit template
git config core.hooksPath .githooks
git config commit.template .gitmessage

# Modern feature-branch ergonomics (clean history, smart conflict resolution, autosquash)
git config pull.rebase true
git config rebase.autoStash true
git config rebase.autoSquash true
git config fetch.prune true
git config merge.conflictStyle zdiff3
git config rerere.enabled true
git config push.autoSetupRemote true
git config branch.sort -committerdate
git config tag.sort version:refname

# Feature-development aliases
git config alias.lg "log --graph --decorate --oneline --all"
git config alias.feature '!f() { [ -n "${1:-}" ] || { echo "Usage: git feature <slug>" >&2; exit 1; }; git switch -c "feat/$1" main; }; f'
git config alias.fix '!f() { [ -n "${1:-}" ] || { echo "Usage: git fix <slug>" >&2; exit 1; }; git switch -c "fix/$1" main; }; f'
git config alias.fixup '!f() { git commit --fixup "${1:-HEAD}"; }; f'
git config alias.sync-main '!git rebase -i --autosquash main'
git config alias.finish '!f() { cur="$(git symbolic-ref --short HEAD)"; [ "$cur" != "main" ] || { echo "Already on main" >&2; exit 1; }; git switch main && git merge --no-ff "$cur" -m "Merge branch '\''$cur'\'' into main" && git branch -d "$cur"; }; f'
git config alias.wt-add '!f() { [ -n "${1:-}" ] || { echo "Usage: git wt-add <slug>" >&2; exit 1; }; git worktree add -b "feat/$1" "../wt-$1" main; }; f'
git config alias.wt-list "worktree list"

echo "Configured advanced Git workflow for $repo_root:"
echo "  - Hooks enabled: .githooks/{pre-commit,commit-msg,pre-push}"
echo "  - Rebase + autoStash + autoSquash + rerere + zdiff3 enabled"
echo "  - Aliases installed: git feature, git fix, git fixup, git sync-main, git finish, git wt-add, git wt-list, git lg"
