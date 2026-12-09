#!/bin/sh
# Safety net: after the post-run chain finishes, commit generated reports, figures and cached predictions.
cd "$(dirname "$0")/.."
while systemctl --user is-active -q downshift-post; do sleep 120; done
git add reports docs results 2>/dev/null
git diff --cached --quiet && exit 0
git commit -qm "Add overnight results: M1-M4 reports, figures and cached test predictions" && git push -q
