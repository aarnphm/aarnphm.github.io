#!/usr/bin/env bash
# Check and deploy the bot. Use --fast to skip the checks.
set -euo pipefail
here="$(dirname "$(realpath "$0")")"
cd "$here/../.."
bin=node_modules/.bin
config=harness/instagram-agent/wrangler.toml
log="$(mktemp -d)"
trap 'rm -rf "$log"' EXIT

if [[ "${1:-}" != --fast ]]; then
  echo 'Checking...'
  "$bin/tsc" -p harness/instagram-agent/tsconfig.json --noEmit &
  types=$!
  "$bin/oxlint" harness/instagram-agent &
  lint=$!
  node harness/instagram-agent/e2e/run.mjs > "$log/e2e" 2>&1 || { cat "$log/e2e"; exit 1; }
  wait "$types"
  wait "$lint"
  tail -1 "$log/e2e"
fi

# Uploads to Cloudflare sometimes fail for no lasting reason, so try twice.
for attempt in 1 2; do
  if "$bin/wrangler" deploy -c "$config" 2>&1 | tee "$log/deploy"; then break; fi
  [[ $attempt == 1 ]] || { echo 'The deploy failed twice. The old version is still running.' >&2; exit 1; }
  echo 'Trying once more...'
done
version="$(sed -n 's/.*Current Version ID: \([0-9a-f]\{8\}\).*/\1/p' "$log/deploy")"

# The running bot changes over within about 30 seconds. This only watches, so a paused bot stays paused.
for _ in {1..25}; do
  if "$here/agent.sh" status 2>/dev/null | grep -q "\"version\": \"$version\""; then
    echo "Running version $version."
    exit 0
  fi
  sleep 3
done
echo "Deployed $version, but the bot has not switched to it yet. Check: insta-agent status" >&2
exit 1
