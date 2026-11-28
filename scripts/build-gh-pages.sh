#!/usr/bin/env bash
# Rebuild and push the gh-pages branch (the GitHub Pages deploy artifact).
#
# The gh-pages branch is generated, never edited by hand. Its tree is:
#
#   index.html, app.js, style.css   <- web/*, copied to the repo root
#   data/                           <- data/ as-is (scores + sample wavs)
#   CNAME                           <- the Pages domain (see DOMAIN below)
#   README.md                       <- this note, generated below
#
# Run after any change to web/ or data/. Pushes to origin/gh-pages.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

BRANCH="gh-pages"
DOMAIN="libritts-ranking.github.io"
WT="$(mktemp -d)"
trap 'git worktree remove --force "$WT" >/dev/null 2>&1 || true; rm -rf "$WT"' EXIT

# What we are building from, for the commit message.
SRC_BRANCH="$(git branch --show-current)"
SRC_SHA="$(git rev-parse --short HEAD)"

if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
  # Check the branch out (not detached) so the rebuild commit moves it
  # and `push origin $BRANCH` actually pushes the new tree.
  git worktree add "$WT" "$BRANCH" || {
    echo "error: $BRANCH is checked out in another worktree (git worktree list)" >&2
    exit 1
  }
else
  git worktree add --orphan -b "$BRANCH" "$WT"
fi

# Wipe the previous site (everything except the worktree's .git file)
# and copy the current web/ and data/ into place.
find "$WT" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
cp -a web/. "$WT"/
cp -a data "$WT"/data

cat > "$WT/README.md" <<'EOF'
# gh-pages — generated, do not edit

This branch is the GitHub Pages deploy artifact for this repo. It is
rebuilt by `scripts/build-gh-pages.sh` from the working branch
(`web/*` copied to the root, plus `data/`). Make changes there, then
re-run the script.
EOF

# Serve the site at the apex of the *.github.io subdomain.
printf '%s\n' "$DOMAIN" > "$WT/CNAME"

git -C "$WT" add -A
if git -C "$WT" diff --cached --quiet; then
  echo "pages: up to date, nothing to push"
else
  git -C "$WT" commit -m "pages: rebuild from ${SRC_BRANCH:-detached} @ ${SRC_SHA}"
  git -C "$WT" push origin "$BRANCH"
  echo "pages: rebuilt and pushed to origin/$BRANCH"
fi
