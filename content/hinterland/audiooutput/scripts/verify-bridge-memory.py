#!/usr/bin/env python3
"""Exercise one long-lived Chromium native messaging connection on macOS."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

project = Path(__file__).resolve().parents[1]
artifacts = project.parents[2] / 'docs/verification/audiooutput/artifacts'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
  'executable',
  type=Path,
  nargs='?',
  default=project / 'dist/Audio Output.app/Contents/MacOS/AudioOutput',
)
args = parser.parse_args()


def footprint(pid: int) -> int:
  report = subprocess.check_output(
    ['footprint', '--noCategories', '-f', 'bytes', '-p', str(pid)], text=True
  )
  return int(
    next(
      line.split()[1]
      for line in report.splitlines()
      if 'phys_footprint:' in line
    )
  )


artifacts.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=artifacts) as home:
  config = Path(home) / 'Library/Application Support/AudioOutput/sites.json'
  config.parent.mkdir(parents=True)
  rule = dict(
    id='music.youtube.com',
    name='Probe',
    outputUID='',
    outputName='Normal output',
  )
  config.write_text(json.dumps(dict(enabled=False, sites=[rule])))
  with subprocess.Popen(
    [args.executable, '--native-host'],
    env=dict(os.environ, CFFIXED_USER_HOME=home, HOME=home),
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
  ) as host:
    assert host.stdin and host.stdout
    body = b'{"type":"snapshot"}'
    frame = struct.pack('<I', len(body)) + body
    for count in range(1, 10101):
      host.stdin.write(frame)
      host.stdin.flush()
      size = struct.unpack('<I', host.stdout.read(4))[0]
      reply = json.loads(host.stdout.read(size))
      assert reply['configuration'] == dict(enabled=False, sites=[rule])
      if count in (100, 5100, 10100):
        current = footprint(host.pid)
        print(f'{count} snapshots: {current:,} bytes')
        if count == 100:
          initial = current
    host.stdin.close()
    assert host.wait(timeout=5) == 0
    growth = current - initial
    print(f'Growth after warmup: {growth:,} bytes per 10,000 snapshots')
    assert growth < 8 * 1024 * 1024, (
      'Idle bridge footprint grew by at least 8 MiB'
    )
