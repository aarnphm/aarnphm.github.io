#!/usr/bin/env bash
# Log the bot in and control it. Run it in your own terminal, not through an agent.
#   insta-agent login <thread-id>   store the secrets and start (cookies come from the clipboard)
#   insta-agent status | pause | resume
#   insta-agent log [username]      newest 1,000 saved messages
#   insta-agent users               who is saved, and how much each wrote
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
env_file=../../.env
url="https://a-box-of.aarnphm.workers.dev"

value() { sed -n "s/^$1=//p" "$env_file" | tail -1 | sed "s/^[\"']//; s/[\"']\$//"; }
call() {
  printf 'header = "Authorization: Bearer %s"\n' "$(value INSTAGRAM_AGENT_TOKEN)" |
    curl -sS --max-time 15 --fail-with-body -K - -X "$1" "$url$2" | python3 -m json.tool --no-ensure-ascii
}

login() {
  local thread="${1:?thread id, the number after /direct/t/ in the chat URL}"
  cat <<'TEXT'
1. In a private window, log in to instagram.com as the bot and open the group chat.
2. Open DevTools > Network, reload, and click the first request (the page itself).
3. Under Request Headers, copy the whole value of "cookie".
4. Close the window without logging out: logging out ends the session.
TEXT
  read -rp 'Press Enter once the cookie value is on the clipboard. '
  local cookies
  cookies="$(pbpaste | tr -d '\r\n' | sed 's/^[Cc]ookie: *//')"
  for name in sessionid csrftoken ds_user_id; do
    [[ "$cookies" == *"$name="* ]] || { echo "The clipboard has no $name cookie." >&2; exit 1; }
  done
  [[ -n "$(value GEMINI_API_KEY)" ]] || { echo "GEMINI_API_KEY is missing from .env." >&2; exit 1; }
  if [[ -z "$(value INSTAGRAM_AGENT_TOKEN)" ]]; then
    printf '\nINSTAGRAM_AGENT_TOKEN=%s\n' "$(openssl rand -hex 24)" >> "$env_file"
  fi
  COOKIES="$cookies" THREAD="$thread" GEMINI="$(value GEMINI_API_KEY)" \
    TOKEN="$(value INSTAGRAM_AGENT_TOKEN)" python3 -c '
import json, os
print(json.dumps({
    "INSTAGRAM_COOKIES": os.environ["COOKIES"],
    "INSTAGRAM_THREAD_ID": os.environ["THREAD"],
    "GEMINI_API_KEY": os.environ["GEMINI"],
    "ADMIN_TOKEN": os.environ["TOKEN"],
}))' | ../../node_modules/.bin/wrangler secret bulk -c wrangler.toml
  pbcopy < /dev/null
  echo 'Stored, and the clipboard is cleared. Starting...'
  sleep 5
  call POST /resume
}

case "${1:-}" in
  login) login "${2:-}" ;;
  status) call GET /status ;;
  pause) call POST /pause ;;
  resume) call POST /resume ;;
  users) call GET /users ;;
  log) call GET "/log${2:+?user=$2}" ;;
  *) sed -n '2,6p' agent.sh; exit 1 ;;
esac
