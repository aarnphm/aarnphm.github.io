# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Carry a saved Gemma bake forward to the current latent sidecar without inference."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from features import Texts, load_canon
from label import MODEL, REVISION
from plt_bake import MAGIC, VERSION, build_index

BAKES = Path('quartz/.quartz-cache/latent-bake')
HEADER = struct.Struct('<4s6I')


def read_json(path: Path):
  return json.loads(path.read_text(encoding='utf-8'))


def write_json(path: Path, data) -> None:
  path.write_text(
    json.dumps(data, ensure_ascii=False) + '\n', encoding='utf-8'
  )


class Sidecar:
  def __init__(self, root: Path, digest: str):
    side = root / digest
    index = read_json(side / 'index.json')
    if index['hash'] != digest:
      raise ValueError(f'{side}: sidecar hash mismatch')
    self.docs = read_json(side / 'docs.json')
    self.doc_of = np.fromfile(side / 'rowdoc.u32', dtype='<u4')
    self.canon = load_canon(side, len(self.doc_of))
    kinds = np.array([self.docs[int(i)]['s'] for i in self.doc_of])
    self.texts = Texts(side, self.docs, index['part'], kinds)

  def identity(self, row: int) -> tuple[str, str, str] | None:
    if row < 0 or row >= len(self.doc_of) or self.canon[row] != row:
      return None
    doc = self.docs[int(self.doc_of[row])]
    text = self.texts.text(row).strip()
    return (doc['s'], doc['id'], text) if text else None

  def candidates(self, document_keys: set[tuple[str, str]]):
    for doc in self.docs:
      if (doc['s'], doc['id']) in document_keys:
        yield from range(doc['r0'], doc['r0'] + doc['n'])


def match_rows(old: Sidecar, current: Sidecar, rows: set[int]):
  source = {}
  for row in sorted(rows):
    identity = old.identity(row)
    if identity is not None:
      source[row] = identity
  counts = Counter(source.values())
  targets = {}
  for row in current.candidates({key[:2] for key in source.values()}):
    identity = current.identity(row)
    if identity not in counts:
      continue
    if identity in targets:
      targets[identity] = None
    else:
      targets[identity] = row
  for row, identity in source.items():
    target = targets.get(identity)
    if counts[identity] == 1 and target is not None:
      yield row, target, identity[2]


def copy_codes(src: Path, dest: Path, meta: dict, count: int) -> None:
  with src.open('rb') as fh:
    header = fh.read(HEADER.size)
  magic, version, tokens, layers, top, attention, attn_top = HEADER.unpack(
    header
  )
  if (magic, version, tokens, layers, top, attention, attn_top) != (
    MAGIC,
    VERSION,
    count,
    meta['layers'],
    meta['top'],
    len(meta['attnLayers']),
    meta['attnTop'],
  ):
    raise ValueError(f'{src}: row header does not match bake metadata')
  if src.stat().st_size != HEADER.size + tokens * (
    8 + 4 * (layers * top + attention * attn_top)
  ):
    raise ValueError(f'{src}: incomplete row data')
  shutil.copyfile(src, dest)


def rebind(root: Path, previous: Path, output: Path, digest: str) -> dict:
  meta_path = previous / 'meta.json'
  meta = read_json(meta_path)
  if meta['sidecar'] == digest or previous.name != meta['sidecar'][:8]:
    raise ValueError('expected a bake from a different sidecar generation')
  if (meta['model'], meta['revision'], meta['spans']) != (
    MODEL,
    REVISION,
    'utf16',
  ):
    raise ValueError(
      'the previous bake uses a different model, revision or span format'
    )
  checkpoint = Path(meta['plt']).resolve(strict=True)
  for layer in range(meta['layers']):
    weights = checkpoint / f'L{layer:02d}.safetensors'
    if weights.stat().st_mtime_ns > meta_path.stat().st_mtime_ns:
      raise ValueError(f'{weights}: checkpoint is newer than the bake')
  old = Sidecar(root, meta['sidecar'])
  current = Sidecar(root, digest)
  rows = {int(key): value for key, value in meta['rows'].items()}
  graphs = {
    int(path.stem): path for path in previous.glob('graphs/[0-9]*.json')
  }
  receipts = {}
  (output / 'rows').mkdir()
  (output / 'graphs').mkdir()
  texts = {}
  count = Counter()
  print(
    f'[rebind] matching {len(rows)} activation rows and {len(graphs)} graphs',
    flush=True,
  )
  for before, after, text in match_rows(
    old, current, rows.keys() | graphs.keys()
  ):
    text_units = len(text.encode('utf-16-le')) // 2
    if before in rows:
      copy_codes(
        previous / 'rows' / f'{before}.bin',
        output / 'rows' / f'{after}.bin',
        meta,
        rows[before][0],
      )
      receipts[str(after)] = rows[before]
      texts[after] = text
      count['activationRows'] += 1
    if before in graphs:
      graph = read_json(graphs[before])
      passage = graph['passage']
      if (
        passage['row'] != before
        or (graph['model'], graph['revision'])
        != (meta['model'], meta['revision'])
        or Path(graph['plt']).resolve() != checkpoint
        or passage.get('live')
        or not 0 <= passage['start'] <= passage['end'] <= text_units
        or not 0 <= passage['target'][0] <= passage['target'][1] <= text_units
      ):
        raise ValueError(
          f'{graphs[before]}: graph provenance or span mismatch'
        )
      passage['row'] = after
      write_json(output / 'graphs' / f'{after}.json', graph)
      count['graphs'] += 1

  if not receipts:
    raise ValueError(
      'no exact passages matched; the new sidecar needs a fresh bake'
    )
  stats = {
    'from': meta['sidecar'],
    'to': digest,
    'activationRows': count['activationRows'],
    'previousActivationRows': len(rows),
    'graphs': count['graphs'],
    'previousGraphs': len(graphs),
  }
  print(f'[rebind] {json.dumps(stats)}', flush=True)
  build_index(output, meta['layers'], meta['width'], 32, texts)
  write_json(
    output / 'meta.json',
    {**meta, 'sidecar': digest, 'plt': str(checkpoint), 'rows': receipts},
  )
  return stats


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--from-bake', type=Path, required=True)
  parser.add_argument('--content', type=Path, default=Path('content'))
  parser.add_argument('--directory', default='embeddings')
  parser.add_argument('--out', type=Path)
  args = parser.parse_args()
  root = args.content / args.directory / 'latent'
  digest = read_json(root / 'index.json')['hash']
  output = args.out or BAKES / digest[:8]
  if output.exists():
    parser.error(f'refusing to replace existing bake {output}')
  output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(prefix='.rebind-', dir=output.parent) as tmp:
    staged = Path(tmp) / digest[:8]
    staged.mkdir()
    stats = rebind(root, args.from_bake, staged, digest)
    if read_json(root / 'index.json')['hash'] != digest:
      parser.error('the active sidecar changed during the rebind')
    if output.exists():
      parser.error(f'refusing to replace existing bake {output}')
    staged.rename(output)
  print(json.dumps({'output': str(output), **stats}), flush=True)


if __name__ == '__main__':
  main()
