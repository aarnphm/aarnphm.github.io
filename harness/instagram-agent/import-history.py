"""Turns an Instagram data export of one chat into batches for `insta-agent import`.

Reads every message_*.json in the folder and prints one JSON array per line.
"""

import json
import pathlib
import re
import sys

BATCH = 1000
REACTION = re.compile(r'^(Reacted .+ to your message|Liked a message)\s*$')
MEDIA = {
  'photos': '[photo]',
  'videos': '[video]',
  'audio_files': '[voice message]',
  'gifs': '[gif]',
  'sticker': '[sticker]',
}


def fix(text: str) -> str:
  """Exports write each UTF-8 byte as its own character."""
  try:
    return text.encode('latin-1').decode('utf-8')
  except UnicodeError:
    return text


def convert(raw: dict) -> dict | None:
  text = fix(raw.get('content', '')).strip()
  if REACTION.match(text) or raw.get('is_unsent'):
    return None
  row = {'ts': raw['timestamp_ms'], 'name': fix(raw['sender_name'])}
  if share := raw.get('share'):
    parts = (fix(share.get('share_text', '')), share.get('link', ''))
    # Instagram adds this sentence when a post is shared with no comment.
    note = '' if re.search(r' sent an attachment\.$', text) else text
    return row | {
      'kind': 'media',
      'text': f'[shared] {" | ".join(filter(None, (note, *parts)))}',
    }
  if text:
    return row | {'kind': 'text', 'text': text}
  label = next(
    (label for key, label in MEDIA.items() if key in raw), '[attachment]'
  )
  return row | {'kind': 'media', 'text': label}


def main(folder: str) -> None:
  files = sorted(pathlib.Path(folder).expanduser().glob('message_*.json'))
  if not files:
    sys.exit(
      f'No message_*.json in {folder}. Export your messages as JSON, not HTML.'
    )
  rows = [
    row
    for file in files
    for raw in json.loads(file.read_text())['messages']
    if (row := convert(raw))
  ]
  rows.sort(key=lambda row: row['ts'])
  print(f'{len(rows)} messages in {len(files)} files', file=sys.stderr)
  for start in range(0, len(rows), BATCH):
    print(json.dumps(rows[start : start + BATCH]))


if __name__ == '__main__':
  main(sys.argv[1])
