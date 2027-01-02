#!/usr/bin/env bash
# src and assets → ../../artifacts/report-web, the page that srf_gym.report fills in. Only for changing the page: making a report needs neither Node nor this.
#   ./build.sh [pnpm install options, e.g. --offline]
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f ../../../dooboostore-develop/packages/@dooboostore/simple-web-component/src/index.ts ]; then
  echo "[srf-gym] the page is built with SWC from the packages repository, next to srf-gym. Get it with (in $(cd ../.. && pwd)):" >&2
  echo "  git clone https://github.com/dooboostore-develop/packages.git ../dooboostore-develop/packages" >&2
  exit 1
fi
pnpm install --frozen-lockfile "$@"
wrong=$(node_modules/.bin/tsc --noEmit | grep '^src' || true)   # shortcut: SWC's own sources do not pass strict, only ours are looked at; drop the grep when they do
[ -z "$wrong" ] || { echo "$wrong" >&2; exit 1; }   # what was built stays as it was
node build.mjs
