#!/usr/bin/env bash
# Log the bot in and control it. Run it in your own terminal, not through an agent.
#   insta-agent login <thread-id>   store the secrets and start (cookies come from the clipboard)
#   insta-agent status | pause | resume
#   insta-agent deploy [--fast]    check, deploy and restart (--fast skips the checks)
#   insta-agent log [username]      newest 1,000 saved messages
#   insta-agent poll [--once] [--json]   follow messages, thinking, tools and problems as they happen
#   insta-agent ask <username> <text> [primed|compact|full|control]   what it would answer that person, without posting
#   insta-agent persona [name]      who it can be, or who answers when nobody says a name
#   insta-agent persona push [name]   upload personas/<name>.md, or all of them; also: show, remove <name>
#   insta-agent import <folder>     add older history from an Instagram data export (JSON)
#   insta-agent describe <folder>   describe the photos, videos and voice messages in that export
#   insta-agent memory [--pretty [line]]   its notes, reference page and chat summary (--pretty draws them)
#   insta-agent voice               rewrite its notes on the group and each person, and the reference page, now
#   insta-agent sources             searches and links behind the newest web answers
#   insta-agent users               who is saved, and how much each wrote
set -euo pipefail
from="$PWD"
here="$(dirname "$(realpath "$0")")"
cd "$here"
env_file=../../.env
url="https://i.aarnphm.xyz/api"

value() { sed -n "s/^$1=//p" "$env_file" | tail -1 | sed "s/^[\"']//; s/[\"']\$//"; }
call() {
  printf 'header = "Authorization: Bearer %s"\n' "$(value INSTAGRAM_AGENT_TOKEN)" |
    curl -sS --max-time "${3:-15}" --fail-with-body -K - -X "$1" ${4:+--data-binary "@$4"} "$url$2" | python3 -m json.tool --no-ensure-ascii
}

ask() {
  local body
  body="$(mktemp)"
  python3 -c 'import json, sys; print(json.dumps({"username": sys.argv[1], "request": sys.argv[2], "variant": sys.argv[3]}))' \
    "${1:?username of the person asking}" "${2:?what they ask}" "${3:-primed}" > "$body"
  call POST /ask 240 "$body" | save_pictures
  rm -f "$body"
}

# Formulas come back as text, so they are saved as files to look at.
save_pictures() {
  python3 -c '
import base64, json, sys, tempfile
answer = json.load(sys.stdin)
for picture in answer.get("pictures", []):
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as file:
        file.write(base64.b64decode(picture["png"]))
    picture["png"] = file.name
print(json.dumps(answer, indent=4, ensure_ascii=False))'
}

# Runs from the caller's folder, so a relative export path works.
import_history() {
  local batches batch
  batches="$(mktemp -d)"
  (cd "$from" && python3 "$here/import-history.py" "${1:?folder with message_1.json}") |
    split -l 1 - "$batches/"
  for batch in "$batches"/*; do call POST /import 60 "$batch"; done
  rm -rf "$batches"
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
  deploy) ./deploy.sh "${2:-}" ;;
  login) login "${2:-}" ;;
  status) call GET /status ;;
  meter) call GET "/meter${2:+?day=${2}}" ;;
  pause) call POST /pause ;;
  resume) call POST /resume ;;
  users) call GET /users ;;
  persona)
    INSTAGRAM_AGENT_URL="$url" INSTAGRAM_AGENT_TOKEN="$(value INSTAGRAM_AGENT_TOKEN)" \
      python3 "$here/persona.py" "${@:2}"
    ;;
  memory)
    if [[ "${2:-}" == --pretty ]]; then
      call GET '/memory?drawn' 30 | python3 "$here/pretty-memory.py" ${3:+"$3"}
    else
      call GET /memory
    fi
    ;;
  sources) call GET /sources ;;
  voice) call POST /voice 90 ;;
  ask) ask "${2:-}" "${3:-}" "${4:-}" ;;
  import) import_history "${2:-}" ;;
  describe)
    (cd "$from" && INSTAGRAM_AGENT_URL="$url" INSTAGRAM_AGENT_TOKEN="$(cd "$here" && value INSTAGRAM_AGENT_TOKEN)" \
      python3 "$here/describe-media.py" "${2:?folder with message_1.json}")
    ;;
  poll)
    INSTAGRAM_AGENT_URL="$url" INSTAGRAM_AGENT_TOKEN="$(value INSTAGRAM_AGENT_TOKEN)" \
      exec python3 "$here/poll.py" --file "$here/.cache/events.jsonl" "${@:2}"
    ;;
  log) call GET "/log${2:+?user=$2}" ;;
  *) sed -n '2,/^set /{/^#/p;}' agent.sh; exit 1 ;;
esac
