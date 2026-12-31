"""Shows, switches and uploads the bot's personalities.

Each one is a Markdown file in personas/, which git ignores. Without arguments it lists them, and
with a name it switches who answers when nobody says a name.
"""

import argparse
import json
import os
import pathlib
import sys
import urllib.error
import urllib.request

FOLDER = pathlib.Path(__file__).resolve().parent / 'personas'


def call(method: str, body=None):
  request = urllib.request.Request(
    f'{os.environ["INSTAGRAM_AGENT_URL"]}/personas',
    method=method,
    data=None if body is None else json.dumps(body).encode(),
    headers={
      'Authorization': f'Bearer {os.environ["INSTAGRAM_AGENT_TOKEN"]}',
      'User-Agent': 'insta-agent',
    },
  )
  try:
    with urllib.request.urlopen(request, timeout=20) as response:
      return json.load(response)
  except urllib.error.HTTPError as error:
    if error.code == 400:
      sys.exit(json.load(error)['error'])
    sys.exit(
      f'HTTP {error.code}. Just after a deploy the bot needs a few seconds, so try again.'
    )
  except OSError as error:
    sys.exit(f'The bot did not answer: {error}')


def show_all(personas) -> None:
  for persona in personas:
    mark = '*' if persona['active'] else ' '
    start = ' '.join(persona['text'].split())[:60]
    print(
      f'{mark} {persona["name"]:<20}  {persona["model"]:<17}  {persona["thinking"]:<7}  {start}'
    )


def push(folder: pathlib.Path, name) -> None:
  files = {file.name: file.read_text() for file in sorted(folder.glob('*.md'))}
  if name:
    wanted = f'{name}.md'.lower()
    files = {
      file: text for file, text in files.items() if file.lower() == wanted
    }
  if not files:
    sys.exit(f'There is no {name or "*"}.md in {folder}')
  result = call('PUT', {'files': files, 'all': not name})
  print('\n'.join(result['changes']) or 'nothing changed')
  print()
  show_all(result['personas'])


def main() -> None:
  parser = argparse.ArgumentParser(
    prog='insta-agent persona', description=__doc__
  )
  parser.add_argument(
    'action', nargs='?', help='push, show, remove, or the name to switch to'
  )
  parser.add_argument('name', nargs='?', help='for push: only this file')
  parser.add_argument(
    '--folder', type=pathlib.Path, default=FOLDER, help=argparse.SUPPRESS
  )
  options = parser.parse_args()
  action, name = options.action, options.name
  if action in ('show', 'remove') and not name:
    parser.error(f'{action} needs a name')
  if action is None:
    show_all(call('GET'))
  elif action == 'push':
    push(options.folder, name)
  elif action == 'show':
    found = [p for p in call('GET') if p['name'].lower() == name.lower()]
    if not found:
      sys.exit(f'There is no personality called {name}.')
    print(f'{found[0]["model"]}, {found[0]["thinking"]}\n\n{found[0]["text"]}')
  elif action == 'remove':
    show_all(call('DELETE', {'name': name}))
  else:
    show_all(call('POST', {'name': ' '.join(filter(None, [action, name]))}))


if __name__ == '__main__':
  main()
