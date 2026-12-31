import { execFileSync, spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'

const protectedPaths = ['content/posts/25', 'content/posts/26']
const attributes = ['.gitattributes', 'content/.gitattributes', 'content/posts/.gitattributes']
const checked = new Set()

function git(args, input) {
  return execFileSync('git', args, { input, encoding: 'utf8', stdio: ['pipe', 'pipe', 'inherit'] })
}

function checkCommit(commit) {
  const entries = git([
    'ls-tree',
    '-rz',
    '--format=%(objectmode) %(objectname) %(objectsize)%x09%(path)',
    commit,
    '--',
    ...protectedPaths,
  ])
    .split('\0')
    .filter(Boolean)
  if (!entries.length) return
  const paths = entries.map(entry => entry.slice(entry.indexOf('\t') + 1))
  const attrs = git(
    ['check-attr', `--source=${commit}`, '-z', '--stdin', 'filter'],
    paths.join('\0') + '\0',
  ).split('\0')

  for (const [index, entry] of entries.entries()) {
    const [mode, oid, size] = entry.slice(0, entry.indexOf('\t')).split(' ')
    const location = `${commit.slice(0, 12)}:${paths[index]}`
    if (attrs[index * 3 + 2] !== 'lfs') throw new Error(`${location} needs filter=lfs`)
    if (!mode.startsWith('100')) throw new Error(`${location} must be a regular file`)
    if (checked.has(oid)) continue
    // Bound reads of accidentally committed payloads to Git LFS's pointer size limit.
    if (
      Number(size) >= 1024 ||
      spawnSync('git', ['lfs', 'pointer', '--check', '--strict', '--stdin'], {
        input: execFileSync('git', ['cat-file', 'blob', oid]),
        stdio: ['pipe', 'ignore', 'inherit'],
      }).status !== 0
    ) {
      throw new Error(`${location} is not an LFS pointer; fix the offending commit before pushing`)
    }
    checked.add(oid)
  }
}

try {
  const remote = process.argv[2]
  const commits = new Set()
  for (const line of readFileSync(0, 'utf8').split('\n').filter(Boolean)) {
    const [, local, , previous] = line.split(' ')
    if (/^0+$/.test(local)) continue
    const tip = git(['rev-parse', '--verify', `${local}^{commit}`]).trim()
    commits.add(tip)
    // A destination may already have pre-LFS history on a different branch.
    const base = /^0+$/.test(previous) ? [] : [`^${previous}`]
    const history = git([
      'rev-list',
      '--full-history',
      tip,
      ...base,
      '--not',
      `--remotes=${remote}`,
      '--',
      ...protectedPaths,
      ...attributes,
    ])
    for (const commit of history.split('\n')) if (commit) commits.add(commit)
  }
  for (const commit of commits) checkCommit(commit)
} catch (error) {
  process.stderr.write(`pre-push: ${error.message}\n`)
  process.exitCode = 1
}
