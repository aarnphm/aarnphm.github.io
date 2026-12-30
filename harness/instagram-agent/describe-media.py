"""Sends the photos, videos and voice messages of an Instagram data export to the bot.

The bot describes each message's files once and saves that with the message, so running this
again continues where it stopped. Reads INSTAGRAM_AGENT_URL and INSTAGRAM_AGENT_TOKEN.
"""

import base64
import collections
import concurrent.futures
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

# Several large files at once do not fit in the Worker's memory.
SMALL = 1_000_000
AT_ONCE = 6
TRIES = 4


def mime(path: pathlib.Path, kind: str) -> str | None:
  """Some files in an export have no extension, so the type comes from their first bytes."""
  with path.open('rb') as file:
    start = file.read(12)
  if start.startswith(b'\xff\xd8'):
    return 'image/jpeg'
  if start.startswith(b'\x89PNG'):
    return 'image/png'
  if start.startswith(b'RIFF') and start.endswith(b'WEBP'):
    return 'image/webp'
  if start.startswith(b'OggS'):
    return 'audio/ogg'
  if start[4:8] == b'ftyp':
    return 'audio/mp4' if kind == 'audio_files' else 'video/mp4'
  return None


def media(folder: pathlib.Path):
  """The time of each message that has files, with those files."""
  for page in sorted(folder.glob('message_*.json')):
    for raw in json.loads(page.read_text())['messages']:
      found = []
      for kind in ('photos', 'videos', 'audio_files'):
        for item in raw.get(kind, []):
          # Paths in an export start at its top folder. Only the end is used, so none can leave it.
          path = folder.joinpath(
            *pathlib.PurePath(item['uri']).parts[-2:]
          ).resolve()
          if not (path.is_file() and path.is_relative_to(folder)):
            print(f'missing: {item["uri"]}', file=sys.stderr)
          elif type := mime(path, kind):
            found.append((path, type))
          else:
            print(f'unknown type: {item["uri"]}', file=sys.stderr)
      if found:
        yield raw['timestamp_ms'], found


def send(ts: int, files: list) -> str:
  body = {
    'ts': ts,
    'files': [
      {'type': type, 'data': base64.b64encode(path.read_bytes()).decode()}
      for path, type in files
    ],
  }
  request = urllib.request.Request(
    os.environ['INSTAGRAM_AGENT_URL'] + '/describe',
    data=json.dumps(body).encode(),
    headers={
      'authorization': f'Bearer {os.environ["INSTAGRAM_AGENT_TOKEN"]}',
      'content-type': 'application/json',
      'user-agent': 'insta-agent',
    },
  )
  problem = ''
  for attempt in range(TRIES):
    time.sleep(2 * attempt)
    try:
      with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)['result']
    except urllib.error.HTTPError as error:
      problem = f'HTTP {error.code}'
      if error.code < 500:
        break
    except OSError as error:
      problem = type(error).__name__
  return f'failed: {problem}'


def main(folder: str) -> None:
  found = list(media(pathlib.Path(folder).expanduser().resolve()))
  if not found:
    sys.exit(f'No photos, videos or voice messages in {folder}.')
  size = {
    ts: sum(path.stat().st_size for path, _ in files) for ts, files in found
  }
  results = collections.Counter()
  for workers, large in ((AT_ONCE, False), (1, True)):
    batch = [item for item in found if (size[item[0]] > SMALL) == large]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
      for result in pool.map(lambda item: send(*item), batch):
        results[result] += 1
        print(f'\r{results.total()} of {len(found)}', end='', file=sys.stderr)
  print(file=sys.stderr)
  print(json.dumps(results, indent=4))


if __name__ == '__main__':
  main(sys.argv[1])
