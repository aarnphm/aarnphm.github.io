"""Bind the three plates into a single offline viewer and a print triptych."""

import argparse
import base64
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / 'quartz/static/low-water'
TITLES = [
  ('half-gate', '2', 'the half gate'),
  ('third-house', '3', 'the third house'),
  ('sixth-light', '6', 'the sixth light'),
]


def data_url(path: Path, mime: str) -> str:
  return f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode(
    'ascii'
  )


def bind(out: Path) -> None:
  assets = {
    'cameras.json': data_url(ASSETS / 'cameras.json', 'application/json')
  }
  for slug, _, _ in TITLES:
    for suffix, mime in [
      ('webp', 'image/webp'),
      ('mp4', 'video/mp4'),
      ('splat', 'application/octet-stream'),
      ('motion.json', 'application/json'),
    ]:
      name = f'{slug}.{suffix}'
      assets[name] = data_url(ASSETS / name, mime)
  html = (ASSETS / 'index.html').read_text()
  html = html.replace(
    '../icon.webp', data_url(ASSETS.parent / 'icon.webp', 'image/webp')
  )
  css = (ASSETS / 'plates.css').read_text()
  css = css.replace(
    '../SpaceGrotesk-VariableFont_wght.ttf',
    data_url(ASSETS.parent / 'SpaceGrotesk-VariableFont_wght.ttf', 'font/ttf'),
  )
  # Garden's other two faces are served by its font service. Local copies and
  # the specified system fallbacks cover a disconnected edition.
  css = re.sub(r',?\s*url\(["\']?/fonts/[^)]+\)\s*format\([^)]*\)', '', css)
  html = html.replace(
    '<link rel="stylesheet" href="plates.css" />', f'<style>{css}</style>'
  )
  scripts = (
    '<script type="application/json" id="edition">'
    + json.dumps(assets)
    + '</script>'
  )
  for name in ('motion.js', 'orbit.js', 'plates.js'):
    html = html.replace(f'<script src="{name}" defer></script>', '')
    scripts += '<script>' + (ASSETS / name).read_text() + '</script>'
  html = html.replace('</body>', scripts + '</body>')
  for slug, _, _ in TITLES:
    for suffix in ('webp', 'splat'):
      name = f'{slug}.{suffix}'
      html = html.replace(f'="{name}"', f'="{assets[name]}"')
  (out / 'low-water.html').write_text(html)


def triptych(out: Path) -> None:
  paper, ink, line = (255, 252, 240), (27, 27, 22), (181, 180, 165)
  im = Image.new('RGB', (1830, 598), paper)
  draw = ImageDraw.Draw(im)
  face = str(ASSETS.parent / 'SpaceGrotesk-VariableFont_wght.ttf')
  title = ImageFont.truetype(face, 47)
  name = ImageFont.truetype(face, 26)
  label = ImageFont.truetype(face, 18)
  draw.text((31, 14), 'low water', font=title, fill=ink, stroke_width=0)
  draw.text(
    (1798, 52),
    'water rights along the river',
    font=label,
    fill=ink,
    anchor='rs',
  )
  draw.line((32, 81, 1798, 81), fill=line, width=1)
  for i, (slug, denominator, station) in enumerate(TITLES):
    x = 32 + i * 595
    plate = Image.open(ASSETS / f'{slug}.webp').resize(
      (571, 428), Image.Resampling.LANCZOS
    )
    im.paste(plate, (x, 91))
    draw.line((x, 523, x + 570, 523), fill=line)
    draw.text((x, 536), '1', font=label, fill=ink)
    draw.line((x + 4, 565, x + 21, 541), fill=ink, width=2)
    draw.text((x + 17, 550), denominator, font=label, fill=ink)
    draw.text((x + 52, 538), station, font=name, fill=ink)
  im.save(out / 'low-water.png', optimize=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('output', type=Path)
  output = parser.parse_args().output
  output.mkdir(parents=True, exist_ok=True)
  bind(output)
  triptych(output)
