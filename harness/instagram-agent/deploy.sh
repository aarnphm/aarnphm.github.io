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

running() { "$here/agent.sh" status 2>/dev/null | sed -n 's/.*"version": "\(.*\)".*/\1/p' || true; }
before="$(running)"

# Requests to Cloudflare sometimes fail for no lasting reason, so try twice.
finished=no
for _ in 1 2; do
  if "$bin/wrangler" deploy -c "$config"; then
    finished=yes
    break
  fi
done

# The running bot changes over within about 30 seconds. This only watches, so a paused bot stays
# paused. Even a deploy that fails late can have replaced the code, so it looks in any case.
for _ in {1..15}; do
  now="$(running)"
  if [[ -n "$now" && "$now" != "$before" ]]; then
    echo "Running version $now."
    [[ $finished == yes ]] && exit 0
    echo 'A later step of the deploy failed, such as the schedule. Run it again.' >&2
    exit 1
  fi
  sleep 3
done
echo "Still running ${before:-an unknown version}. Check: insta-agent status" >&2
exit 1
