"""Draws the bot's memory for `insta-agent memory --pretty [line]`. Reads GET /memory?drawn=1."""

import json
import shutil
import sys
import textwrap

COLOR = sys.stdout.isatty()
WIDTH = min(shutil.get_terminal_size((100, 24)).columns, 120)


def paint(code, text):
  return f'\033[{code}m{text}\033[0m' if COLOR else text


def heading(text):
  print(f'\n{paint("1", text)}')


def wrapped(text, first='', rest=None):
  rest = first if rest is None else rest
  room = max(30, WIDTH - max(len(first), len(rest)))
  for n, line in enumerate(textwrap.wrap(text, room) or ['']):
    print(paint('2', first if n == 0 else rest) + line)


def halves(line):
  level, i = map(int, line.split('/'))
  return [f'{level - 1}/{2 * i}', f'{level - 1}/{2 * i + 1}'] if level else []


def draw(line, nodes, below, stem='', last=True):
  """`below(line)` says whether to go on to the two lines this one was made from."""
  node = nodes[line]
  open_ = (
    [half for half in halves(line) if half in nodes] if below(line) else []
  )
  mark = '●' if node['seen'] else '○'
  print(
    paint('2', stem + ('└─ ' if last else '├─ '))
    + f'{mark} {paint("1", line)}  '
    + paint(
      '2', f'{node["time"]}, {32 * 2 ** int(line.split("/")[0]):,} messages'
    )
  )
  inner = stem + ('   ' if last else '│  ')
  # An opened line only sorts the ones under it, which say the same in more detail.
  if node['seen'] or not open_:
    wrapped(node['summary'], inner + ('│    ' if open_ else '     '))
  for n, half in enumerate(open_):
    draw(half, nodes, below, inner, n == len(open_) - 1)


def tree(lines, start):
  nodes = {node['line']: node for node in lines}
  if start:
    if start not in nodes:
      sys.exit(f'There is no line {start}.')
    level = int(start.split('/')[0])
    return draw(start, nodes, lambda line: int(line.split('/')[0]) > level - 2)
  made = {half for line in nodes for half in halves(line)}
  leads = {}

  def leads_to_seen(line):
    if line not in leads:
      leads[line] = any(
        half in nodes and (nodes[half]['seen'] or leads_to_seen(half))
        for half in halves(line)
      )
    return leads[line]

  roots = [line for line in nodes if line not in made]
  for n, root in enumerate(roots):
    draw(root, nodes, leads_to_seen, last=n == len(roots) - 1)


def main():
  memory = json.load(sys.stdin)
  start = sys.argv[1] if len(sys.argv) > 1 else None
  if start:
    return tree(memory['tree'], start)
  heading('How the group talks')
  for line in (memory['voice'] or '(nothing yet)').splitlines():
    wrapped(line, '  ')
  heading('People')
  for person in memory['people']:
    wrapped(f'{person["name"]}: {person["about"]}', '  ', '    ')
  heading('Reference page')
  for line in memory['reference']:
    if line:
      wrapped(line, '  ', '    ')
  heading('Notes people asked for')
  for note in memory['notes']:
    wrapped(f'{note["name"]}: {note["text"]} ({note["by"]})', '  ', '    ')
  seen = sum(node['seen'] for node in memory['tree'])
  heading(
    f'Chat summary: {len(memory["tree"]):,} lines. The bot sees the {seen} marked ●'
  )
  print(paint('2', 'Open one with: insta-agent memory --pretty 3/12'))
  tree(memory['tree'], None)


main()
