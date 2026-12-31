"""Follows what the bot does, and keeps a copy in a local file.

The bot keeps its newest 5,000 events. This continues after the last one in the file, so events
from while it was closed are fetched too. Reads INSTAGRAM_AGENT_URL and INSTAGRAM_AGENT_TOKEN.
"""

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

PAUSE = 2
LONGEST_PAUSE = 30
# After a long break, only the newest events are worth showing. The file has them all.
SHOWN = 40
COLORS = {
  'message': 0,
  'answer': 32,
  'problem': 31,
  'skipped': 33,
  'reaction': 36,
}
DIM = 2


def fetch(after: int) -> list[dict]:
  request = urllib.request.Request(
    f'{os.environ["INSTAGRAM_AGENT_URL"]}/events?after={after}',
    headers={
      'Authorization': f'Bearer {os.environ["INSTAGRAM_AGENT_TOKEN"]}',
      'User-Agent': 'insta-agent',
    },
  )
  with urllib.request.urlopen(request, timeout=15) as response:
    return json.load(response)


def last_id(file: pathlib.Path) -> int:
  last = 0
  if file.exists():
    with file.open() as lines:
      for line in lines:
        # The last line is cut short if the computer went off while writing it.
        try:
          last = json.loads(line)['id']
        except ValueError:
          continue
  return last


def seconds(event: dict, key: str) -> str:
  return f'{event[key] / 1000:.1f}s'


def details(event: dict) -> str:
  text = ' '.join((event.get('text') or '').split())
  about = f'{event.get("name", "?")}: {text[:160]}'
  kind = event['kind']
  if kind == 'message':
    return f'{about}  (read after {seconds(event, "late")})'
  if kind in ('answer', 'passed'):
    spent = f'{seconds(event, "ms")} thinking, {event["turns"]} steps, ${event["usd"]:.2f}'
    return f'{event.get("as", "Bob")}, {seconds(event, "total")} after they wrote, {spent} | {about}'
  if kind == 'step':
    searched = event['searched']
    return seconds(event, 'ms') + (
      f', searched {", ".join(searched)}' if searched else ''
    )
  if kind == 'tool':
    args = ' '.join(json.dumps(event['args'], ensure_ascii=False).split())
    failed = ' FAILED' if event['failed'] else ''
    return f'{event["tool"]} {seconds(event, "ms")}{failed} {args[:200]}'
  if kind == 'reaction':
    return f'{event["emoji"]} | {about}'
  if kind in ('thinking', 'edited', 'skipped'):
    return about
  if kind == 'problem':
    return event['problem']
  rest = {
    key: value
    for key, value in event.items()
    if key not in ('id', 'at', 'kind')
  }
  return ' '.join(str(value) for value in rest.values() if value)


def show(event: dict, raw: bool) -> None:
  if raw:
    print(json.dumps(event, ensure_ascii=False), flush=True)
    return
  clock = time.strftime('%H:%M:%S', time.localtime(event['at'] / 1000))
  line = f'{clock}  {event["kind"]:<8}  {details(event)}'
  if sys.stdout.isatty():
    line = f'\033[{COLORS.get(event["kind"], DIM)}m{line}\033[0m'
  print(line, flush=True)


def catch_up(file: pathlib.Path, after: int) -> list[dict]:
  """Saves every event after this one, page by page."""
  found: list[dict] = []
  while page := fetch(found[-1]['id'] if found else after):
    # Chat text, so only this user may read it.
    with open(
      file, 'a', opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as out:
      out.writelines(
        json.dumps(event, ensure_ascii=False) + '\n' for event in page
      )
    found += page
  return found


def main() -> None:
  parser = argparse.ArgumentParser(
    prog='insta-agent poll', description=__doc__
  )
  parser.add_argument(
    '--once', action='store_true', help='fetch what is new and stop'
  )
  parser.add_argument(
    '--json', action='store_true', help='print whole events, one per line'
  )
  parser.add_argument(
    '--file', type=pathlib.Path, required=True, help='where the copy is kept'
  )
  options = parser.parse_args()
  options.file.parent.mkdir(parents=True, exist_ok=True)
  last = last_id(options.file)
  print(f'Saving to {options.file}', file=sys.stderr)
  pause = PAUSE
  while True:
    try:
      new = catch_up(options.file, last)
      pause = PAUSE
    except (OSError, ValueError) as error:
      # A deploy or a lost connection. A refused token stays refused.
      if options.once or (
        isinstance(error, urllib.error.HTTPError) and error.code < 500
      ):
        sys.exit(f'Could not read events: {error}')
      print(f'{error}, trying again', file=sys.stderr)
      new = []
      last = last_id(options.file)
      pause = min(pause * 2, LONGEST_PAUSE)
    if len(new) > SHOWN and not options.json:
      print(
        f'{len(new) - SHOWN} earlier events are in the file only',
        file=sys.stderr,
      )
      last, new = new[-1]['id'], new[-SHOWN:]
    for event in new:
      show(event, options.json)
      last = event['id']
    if options.once:
      return
    time.sleep(pause)


if __name__ == '__main__':
  try:
    main()
  except (KeyboardInterrupt, BrokenPipeError):
    # Ctrl-C or a closed pipe is how this normally ends.
    os._exit(0)
