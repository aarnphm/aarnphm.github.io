import { MODELS } from '../gemini'
import { cleanName, type Person } from './people'

export type Persona = {
  /** Which Markdown file it came from. It stays the same when the name changes. */
  file: string
  name: string
  text: string
  /** Null means the same as Bob. */
  model: string | null
  thinking: string | null
}

const MAX_TEXT = 6000
const SETTINGS = ['name', 'model', 'thinking']
const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase()

/** Who the bot can be, besides its default self. Kept here because the repository is public. */
export class Personas {
  constructor(
    private storage: DurableObjectStorage,
    private defaultModel: string,
  ) {
    storage.sql.exec(`CREATE TABLE IF NOT EXISTS persona_files (
      file TEXT PRIMARY KEY, name TEXT NOT NULL, text TEXT NOT NULL, model TEXT, thinking TEXT
    )`)
  }

  all() {
    return this.storage.sql.exec<Persona>('SELECT * FROM persona_files ORDER BY name').toArray()
  }

  find(name: string) {
    return this.all().find(persona => same(persona.name, name))
  }

  remove(name: string) {
    const { file } = this.find(name) ?? {}
    if (file) this.storage.sql.exec('DELETE FROM persona_files WHERE file = ?', file)
  }

  /**
   * Takes over Markdown files as they are now, or nothing at all if one is wrong. When these are
   * `all` of them, a personality without a file is removed. Returns what changed, in words.
   */
  push(files: Record<string, string>, all: boolean, people: Person[]) {
    const before = this.all()
    const pushed = Object.entries(files).map(([file, raw]) => this.read(file, raw, people))
    const wrong = pushed.find(persona => typeof persona === 'string')
    if (wrong !== undefined) return { error: wrong as string }
    const wanted = pushed as Persona[]
    const kept = all ? [] : before.filter(({ file }) => !(file in files))
    const now = [...kept, ...wanted]
    const twice = now.find((a, i) => now.some((b, j) => j < i && same(a.name, b.name)))
    if (twice) return { error: `Two files are called ${twice.name}.` }

    // A renamed file is the same personality when its description did not change.
    const earlier = (persona: Persona) =>
      before.find(({ file }) => file === persona.file) ??
      before.find(old => old.text === persona.text && !now.some(({ file }) => file === old.file))
    const renamed = new Map<string, string>()
    const changes: string[] = []
    for (const persona of wanted) {
      const old = earlier(persona)
      if (!old) changes.push(`added ${persona.name}`)
      else {
        renamed.set(old.name, persona.name)
        if (old.name !== persona.name) changes.push(`renamed ${old.name} to ${persona.name}`)
        const edited = (['text', 'model', 'thinking'] as const).filter(
          key => old[key] !== persona[key],
        )
        if (edited.length) changes.push(`updated ${persona.name} (${edited.join(', ')})`)
      }
    }
    for (const { name } of before) {
      const stays = renamed.has(name) || kept.some(persona => persona.name === name)
      if (!stays) changes.push(`removed ${name}, because its file is gone`)
    }
    this.storage.transactionSync(() => {
      this.storage.sql.exec('DELETE FROM persona_files')
      for (const { file, name, text, model, thinking } of now) {
        this.storage.sql.exec(
          'INSERT INTO persona_files (file, name, text, model, thinking) VALUES (?, ?, ?, ?, ?)',
          file,
          name,
          text,
          model,
          thinking,
        )
      }
    })
    return { changes, renamed }
  }

  /** Reads one file: optional settings between two lines of ---, then the description. */
  private read(file: string, raw: string, people: Person[]): Persona | string {
    const [, head = '', body = ''] = /^(?:---\s*\n([\s\S]*?)\n?---\s*(?:\n|$))?([\s\S]*)$/.exec(
      raw.replaceAll('\r', ''),
    )!
    const settings = new Map<string, string>()
    for (const line of head.split('\n').filter(line => /^[^#\s]/.test(line))) {
      const [, key = line, value = ''] = /^(\w+)\s*:\s*(.*)$/.exec(line) ?? []
      if (!SETTINGS.includes(key)) {
        return `${file}: "${key}" is not a setting. There are ${SETTINGS.join(', ')}.`
      }
      settings.set(
        key,
        value
          .replace(/\s+#.*$/, '')
          .replace(/^(["'])(.*)\1$/, '$2')
          .trim(),
      )
    }
    const wantedName = settings.get('name') || file.replace(/\.md$/, '')
    const name = cleanName(wantedName)
    const model = settings.get('model') || null
    const thinking = settings.get('thinking') || null
    const text = body.trim()
    const levels = MODELS[model ?? this.defaultModel]?.thinking
    if (name.length < 3 || name.length > 20) return `${file}: a name has 3 to 20 letters.`
    if (!text) return `${file}: the description is empty.`
    if (text.length > MAX_TEXT) return `${file}: the description is over ${MAX_TEXT} characters.`
    if (!levels) return `${file}: model can be ${Object.keys(MODELS).join(', ')}.`
    if (thinking && !levels.includes(thinking)) {
      return `${file}: thinking can be ${levels.join(', ')} with this model.`
    }
    const person = people.find(({ username, full_name, nickname }) => {
      const names = [username, cleanName(full_name), nickname ?? ''].map(said => said.toLowerCase())
      const words = names.flatMap(said => said.split(/[^\p{L}\p{N}]+/u))
      return [...names, ...words].includes(name.toLowerCase())
    })
    return person
      ? `${file}: people say "${name}" about ${person.username}, and it would answer each time. Try "${name} bot".`
      : { file, name, text, model, thinking }
  }
}
