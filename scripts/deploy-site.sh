#!/bin/bash
# Puts site/tps live on Cloudflare Pages (project tps-sh): tps.sh and mivehchi.app/tps.
# The upload holds the page TWICE: at the root for tps.sh, and under /tps/ because the page loads
# /tps/styles.css and /tps/fonts, and mivehchi.app/tps reads /tps/ from the same host.
# Uploading site/tps alone removes the styling from both addresses.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -z "$(git status --porcelain site)" ] || { echo "commit site/ first"; exit 1; }
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
rsync -a site/tps/ "$out/"
mkdir "$out/tps"
rsync -a --exclude _headers --exclude _redirects site/tps/ "$out/tps/"
npx --yes wrangler@4 pages deploy "$out" --project-name tps-sh --branch main --commit-hash "$(git rev-parse HEAD)" --commit-message "$(git log -1 --format=%s)"
sleep 20
bad=0
for u in https://tps.sh/ https://tps.sh/tps/styles.css https://tps-sh.pages.dev/tps/ https://mivehchi.app/tps/styles.css; do
  code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$u")
  echo "$code $u"
  [ "$code" = 200 ] || bad=1
done
echo "mivehchi.app keeps its copy of /tps for up to a week: purge https://mivehchi.app/tps in the mivehchi.app zone to show a change at once."
exit $bad
