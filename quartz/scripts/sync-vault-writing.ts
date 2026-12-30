import matter from 'gray-matter'
import { execFileSync, spawn } from 'node:child_process'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { slugifyFilePath, type FilePath } from '../util/path'
import { NewWords, proseLines } from '../util/vault-prose'
import { kindOf, topicOf, type VaultWriting } from '../util/vault-writing'
import { vaultWritingCachePath } from '../util/vault-writing-cache'

/**
 * Reads every version of every note since January 1 and counts the words that were new to the
 * vault, by day and note. Notes that were deleted since are left out.
 */

// Text that other people or the site's own jobs wrote: course and paper imports, transcripts,
// catalogue entries, saved links and quotes, and the training log.
const imported =
  /^(\.obsidian|private|templates|courses|library|movies|places|hinterland\/papers|thoughts\/(papers|inference)|fr\/practices|thoughts\/university\/.*\/sfwr-4tb3)\/|^(are\.na|curius|quotes|triathlon)\.md$/
const opened = `${new Date().getFullYear()}-01-01T00:00:00`
const git = (...args: string[]) =>
  execFileSync('git', args, { encoding: 'utf8', maxBuffer: 2 ** 30 })

/** Blob text by id. Private notes sit in git as LFS pointers, so follow those to the local copy. */
function openBlobs() {
  const process = spawn('git', ['cat-file', '--batch'], { stdio: ['pipe', 'pipe', 'inherit'] })
  const output = process.stdout[Symbol.asyncIterator]()
  let buffer = Buffer.alloc(0)
  const more = async () => {
    const { done, value } = await output.next()
    if (done) throw new Error('git cat-file closed early')
    buffer = Buffer.concat([buffer, value])
  }
  return {
    async read(id: string) {
      process.stdin.write(id + '\n')
      while (!buffer.includes(10)) await more()
      const line = buffer.indexOf(10)
      const [, type, size] = buffer.subarray(0, line).toString().split(' ')
      buffer = buffer.subarray(line + 1)
      if (type === 'missing') throw new Error('missing blob ' + id)
      while (buffer.length <= Number(size)) await more()
      const text = buffer.subarray(0, Number(size)).toString()
      buffer = buffer.subarray(Number(size) + 1)
      const pointer = /^version https:\/\/git-lfs[\s\S]*?oid sha256:((\w\w)(\w\w)\w+)/.exec(text)
      if (!pointer) return text
      const file = path.join('.git/lfs/objects', pointer[2], pointer[3], pointer[1])
      if (existsSync(file)) return readFileSync(file, 'utf8')
      console.warn(`no local copy of ${pointer[1].slice(0, 12)}, so its words are not counted`)
      return ''
    },
    close: () => process.kill(),
  }
}

interface Change {
  id: string
  status: string
  file: string
  note: string
}

/** Commits oldest first. `note` is the path that a file has today, after later renames. */
function history() {
  const log = git(
    'log',
    '--no-merges',
    '--since=' + opened,
    '-M',
    '--raw',
    '--no-abbrev',
    '-z',
    '--format=%x01%aI%x02',
    'HEAD',
    '--',
    'content',
  )
  const renamed = new Map<string, string>()
  const commits = log
    .split('\x01')
    .slice(1)
    .map(record => {
      const [date, files] = record.split('\x02')
      const fields = files.split('\0').map(field => field.trimStart())
      const changes: Change[] = []
      for (let i = 0; i < fields.length; i++) {
        if (!fields[i].startsWith(':')) continue
        const [, , , id, status] = fields[i].split(' ')
        const moved = /^[RC]/.test(status)
        const old = fields[i + 1]
        const file = moved ? fields[i + 2] : old
        const note = renamed.get(file) ?? file
        if (status.startsWith('R')) renamed.set(old, note)
        if (file.endsWith('.md') && status !== 'D') changes.push({ id, status, file, note })
        i += moved ? 2 : 1
      }
      return { date: date.slice(0, 10), changes }
    })
  return commits.reverse()
}

/** What a page may say about a note. Same exclusion rule as the embeddings store. */
function describe(note: string, stored: ReadonlySet<string>): VaultWriting['notes'][number] {
  const file = note.slice('content/'.length)
  const kind = kindOf(file)
  const { data } = matter(readFileSync(note, 'utf8'))
  if (data.protected || data.private || data.draft) return { kind }
  const tags = [data.tags ?? []].flat().map(tag => String(tag).toLowerCase())
  const topic = topicOf(file, tags)
  // Notes kept out of the public repository stay unnamed here too. The stream has its own site.
  if ((stored.has(note) && file !== 'stream.md') || data.noindex || data.unlisted)
    return { kind, topic }
  const title = String(data.title ?? path.basename(file, '.md'))
  return { kind, topic, title, slug: slugifyFilePath(file as FilePath) }
}

const blobs = openBlobs()
const words = new NewWords()
const before = git('rev-list', '-1', '--before=' + opened, 'HEAD').trim()
if (before)
  for (const entry of git('ls-tree', '-r', '-z', before, 'content').split('\0')) {
    const [object, file] = entry.split('\t')
    if (file?.endsWith('.md')) words.learn(proseLines(await blobs.read(object.split(' ')[2])))
  }

const stored = new Set(git('lfs', 'ls-files', '--name-only').split('\n'))
const index = new Map<string, number>()
const writing: VaultWriting = { notes: [], changes: [] }
for (const { date, changes } of history())
  for (const { id, status, note } of changes) {
    // Imports are read too, so that text moved out of one is not counted as new.
    const count = words.count(proseLines(await blobs.read(id)))
    if (imported.test(note.slice('content/'.length)) || !existsSync(note)) continue
    let at = index.get(note)
    if (at === undefined) {
      at = writing.notes.push(describe(note, stored)) - 1
      index.set(note, at)
    }
    if (count) writing.changes.push({ date, note: at, words: count, started: status === 'A' })
  }
blobs.close()
writeFileSync(vaultWritingCachePath, JSON.stringify(writing))
const total = writing.changes.reduce((sum, change) => sum + change.words, 0)
console.log(`${total.toLocaleString('en-US')} new words in ${writing.notes.length} notes`)
