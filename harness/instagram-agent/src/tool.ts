/** The model asked for something that cannot be done. The message is sent back to it. */
export class ToolError extends Error {}

type Args = Record<string, unknown>
/** Everything about one tool: what the model reads, and what happens when it is called. */
export type Tool = {
  name: string
  description: string
  properties: Record<string, object>
  required?: string[]
  run: (args: Args) => string | Promise<string>
}
export type Toolbox = { definitions: object[]; run: (name: string, args: Args) => Promise<string> }

export const string = (description: string) => ({ type: 'string', description })
export const integer = (description: string) => ({ type: 'integer', description })
export const strings = (description: string) => ({
  type: 'array',
  items: { type: 'string' },
  description,
})

/** Arguments come from the model, so any of them can be missing or of the wrong type. */
export const text = (value: unknown) => (typeof value === 'string' ? value : '')
export const list = (value: unknown) => (Array.isArray(value) ? value.map(String) : [])
export const number = (value: unknown) => {
  const parsed = Number(value ?? NaN)
  return Number.isFinite(parsed) ? Math.trunc(parsed) : undefined
}

export function toolbox(tools: Tool[], webSearch: boolean): Toolbox {
  return {
    definitions: [
      ...tools.map(({ name, description, properties, required = [] }) => {
        const parameters = { type: 'object', properties, required }
        return { type: 'function', name, description, parameters }
      }),
      ...(webSearch ? [{ type: 'google_search' }] : []),
    ],
    async run(name, args) {
      try {
        const tool = tools.find(tool => tool.name === name)
        if (!tool) throw new ToolError(`there is no tool called ${name}`)
        return await tool.run(args)
      } catch (error) {
        if (error instanceof ToolError) return `Error: ${error.message}.`
        throw error
      }
    },
  }
}
export const between = (value: unknown, low: number, high: number, fallback: number) =>
  Math.min(high, Math.max(low, number(value) ?? fallback))
