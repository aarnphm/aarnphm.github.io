import { JSON_SCHEMA, load } from 'js-yaml'
import { isDeepStrictEqual } from 'node:util'
import { isRecord, type UnknownRecord } from '../type-guards'

interface Node {
  start: number
  end: number
  value: unknown
  children: Node[]
}

interface Edit {
  start: number
  end: number
  text: string
}

export type MaintenanceDocument = NonNullable<ReturnType<typeof maintenanceDocument>>

// Keep source spans so a rotation doesn't reformat the rest of the frontmatter.
export function maintenanceDocument(source: string) {
  const match = /^(?:\uFEFF)?---\r?\n([\s\S]*?)\r?\n(?:---|\.\.\.)(?:\r?\n|$)/.exec(source)
  if (!match) return null
  const yaml = match[1]
  const offset = source.indexOf(yaml)
  const stack: Node[] = []
  const nodes = new Map<object, Node>()
  const edits = new Map<Node, Edit>()
  const newline = source.includes('\r\n') ? '\r\n' : '\n'
  const document: unknown = load(yaml, {
    schema: JSON_SCHEMA,
    listener(event, state) {
      if (event === 'open') {
        stack.push({ start: state.position, end: state.position, value: undefined, children: [] })
        return
      }
      const node = stack.pop()
      if (!node) throw new Error('Unbalanced maintenance YAML parse')
      node.end = Math.min(state.position, yaml.length)
      node.value = state.result
      stack.at(-1)?.children.push(node)
      if ((isRecord(node.value) || Array.isArray(node.value)) && !nodes.has(node.value))
        nodes.set(node.value, node)
    },
  })
  if (!isRecord(document) || !isRecord(document.maintenance)) return null

  function setField(target: UnknownRecord, key: 'distance' | 'end', text: string) {
    const node = nodes.get(target)
    if (!node) throw new Error(`Maintenance ${key} has no editable YAML mapping`)
    const keyIndex = node.children.findIndex(
      (child, index) => index % 2 === 0 && child.value === key,
    )
    let edit: Edit
    if (keyIndex >= 0) {
      const value = node.children[keyIndex + 1]
      if (!value || (value.value !== null && (key === 'end' || typeof value.value !== 'number')))
        throw new Error(`Invalid maintenance ${key} value`)
      const raw = yaml.slice(value.start, value.end)
      const trimmed = raw.trim()
      const start = value.start + (trimmed ? raw.length - raw.trimStart().length : 0)
      edit = { start, end: start + trimmed.length, text: trimmed ? text : ` ${text}` }
    } else {
      const raw = yaml.slice(node.start, node.end)
      const end = node.start + raw.trimEnd().length
      if (/^\s*(?:&\S+\s+)?\{/.test(raw)) {
        const insertion = node.start + yaml.slice(node.start, end - 1).trimEnd().length
        edit = {
          start: insertion,
          end: insertion,
          text: `${node.children.length ? ', ' : ''}${key}: ${text}`,
        }
      } else {
        const firstKey = node.children[0]
        if (!firstKey) throw new Error(`Cannot add ${key} to an empty block mapping`)
        const indent = firstKey.start - yaml.lastIndexOf('\n', firstKey.start - 1) - 1
        edit = { start: end, end, text: `${newline}${' '.repeat(indent)}${key}: ${text}` }
      }
    }
    const previous = edits.get(node)
    if (previous && previous.text !== edit.text)
      throw new Error('A shared YAML mapping has conflicting maintenance edits')
    edits.set(node, edit)
  }

  return {
    maintenance: document.maintenance,
    setDistance(target: UnknownRecord, distance: number | null) {
      setField(target, 'distance', distance === null ? 'null' : distance.toFixed(2))
      target.distance = distance
    },
    closeRange(target: UnknownRecord, end: string) {
      setField(target, 'end', `'${end}'`)
      target.end = end
    },
    appendRange(target: unknown[], start: string) {
      const node = nodes.get(target)
      if (!node) throw new Error('Chain range has no editable YAML sequence')
      const raw = yaml.slice(node.start, node.end).trimEnd()
      const end = node.start + raw.length
      if (/^\s*(?:&\S+\s+)?\[/.test(raw)) {
        const prefix = raw.slice(0, -1).trimEnd()
        const separator = target.length && !prefix.endsWith(',') ? ', ' : ''
        edits.set(node, {
          start: end - 1,
          end: end - 1,
          text: `${separator}{ start: '${start}', end: null }`,
        })
      } else {
        const indent = /^([ \t]*)-\s/m.exec(raw)?.[1]
        if (indent === undefined) throw new Error('Cannot locate the chain usage list')
        const text = `${newline}${indent}- end: null${newline}${indent}  start: '${start}'`
        edits.set(node, { start: end, end, text })
      }
      target.push({ start, end: null })
    },
    finish() {
      let updated = yaml
      // At a shared insertion point, apply the parent first so the nested list
      // still precedes a newly inserted distance on its parent chain.
      const ordered = [...edits].sort(
        ([a, left], [b, right]) => right.start - left.start || a.start - b.start,
      )
      for (const [, edit] of ordered)
        updated = updated.slice(0, edit.start) + edit.text + updated.slice(edit.end)
      if (!isDeepStrictEqual(load(updated, { schema: JSON_SCHEMA }), document))
        throw new Error(
          'Maintenance edit changed fields beyond the calculated distances and chain ranges',
        )
      return source.slice(0, offset) + updated + source.slice(offset + yaml.length)
    },
  }
}
