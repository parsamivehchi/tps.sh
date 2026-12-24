#!/bin/bash
# Builds web/ and puts it live on Cloudflare Pages (project tps-sh): tps.sh and mivehchi.app/tps.
# The upload holds the page TWICE: at the root for tps.sh, and under /tps/ because the page loads
# /tps/fonts and /tps/icon.svg, and mivehchi.app/tps reads /tps/ from the same host.
#   bash scripts/deploy-site.sh                  build, upload, check
#   bash scripts/deploy-site.sh --stage <dir>    build and lay out the upload in an empty <dir> only
set -euo pipefail
cd "$(dirname "$0")/.."
stage=""
if [ "${1:-}" = "--stage" ]; then
  stage=${2:?--stage needs a directory}
  [ -z "$(ls -A "$stage" 2>/dev/null)" ] || { echo "$stage is not empty"; exit 1; }
elif [ $# -gt 0 ]; then
  echo "unknown argument: $1"; exit 1
else
  [ -z "$(git status --porcelain web scripts)" ] || { echo "commit web/ and scripts/ first"; exit 1; }
fi
sha=$(git rev-parse --short=12 HEAD)
[ -d web/node_modules ] || (cd web && npm ci)
(cd web && BUILD_ID="$sha" npm run build)
if [ -n "$stage" ]; then out=$stage; mkdir -p "$out"; else out=$(mktemp -d); trap 'rm -rf "$out"' EXIT; fi
rsync -a web/dist/ "$out/"
mkdir -p "$out/tps"
rsync -a --exclude _headers --exclude _redirects web/dist/ "$out/tps/"
if [ -n "$stage" ]; then echo "staged build $sha in $out"; exit 0; fi

npx --yes wrangler@4 pages deploy "$out" --project-name tps-sh --branch main --commit-hash "$(git rev-parse HEAD)" --commit-message "$(git log -1 --format=%s)"

# A 200 proves nothing: the page must name this build.
# The page is read whole first: grep -q on a live pipe can stop curl early, which pipefail reports as a miss.
has() { local page; page=$(curl -s -m 15 "$1") || return 1; [[ $page == *"name=\"build\" content=\"$sha\""* ]]; }
bad=0
for u in https://tps.sh/ https://tps-sh.pages.dev/tps/; do
  ok=""
  for _ in 1 2 3 4 5 6; do sleep 10; if has "$u?v=$sha"; then ok=1; break; fi; done
  if [ -n "$ok" ]; then echo "build $sha at $u"; else echo "NOT build $sha at $u"; bad=1; fi
done
for u in https://tps.sh/tps/fonts/geist-latin.woff2 https://tps.sh/og.png https://mivehchi.app/tps/icon.svg; do
  code=$(curl -s -o /dev/null -m 15 -w '%{http_code}' "$u")
  echo "$code $u"
  [ "$code" = 200 ] || bad=1
done
# A warning only: mivehchi.app may keep its old copy for up to a week.
has "https://mivehchi.app/tps?v=$sha" && echo "build $sha at mivehchi.app/tps" ||
  echo "WARNING: mivehchi.app/tps does not show build $sha yet. Purge https://mivehchi.app/tps in the mivehchi.app zone."
exit $bad
