#!/usr/bin/env bash
# Publish the dashboard + latest paper state to the gh-pages branch (one commit, force-pushed) -> GitHub Pages.
DAY=$(date +%F)
STATE="paper/$DAY/scr_state.json"
[ -f "$STATE" ] || exit 0
SITE=$(mktemp -d)
cp docs/index.html "$SITE/index.html"
cp "$STATE" "$SITE/state.json"
touch "$SITE/.nojekyll"
cd "$SITE"
git init -q -b gh-pages
git add -A
git -c user.name="paper-screener-bot" -c user.email="actions@users.noreply.github.com" commit -q -m "live paper state $(date +%H:%M)"
git push -q -f "https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}.git" gh-pages
