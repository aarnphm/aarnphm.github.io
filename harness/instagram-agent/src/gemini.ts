import type { AgentEnv } from './env'
import type { Toolbox } from './tools'

/** Helium list price in USD per million tokens. Thought tokens bill as output. */
const PRICE = { input: 1.5, cached: 0.075, output: 7.5 }
const TIMEOUT_MS = 45_000
const MAX_TURNS = 10
const TRIES = 3

export class GeminiError extends Error {
  constructor(
    message: string,
    readonly retryable: boolean,
  ) {
    super(message)
  }
}

export type Usage = { usd: number; input: number; cached: number; output: number }
export type Lookup = { name: string; args: Record<string, unknown> }
export type Outcome = { text: string; turns: number; lookups: Lookup[] }

type Step = {
  type: string
  id?: string
  name?: string
  arguments?: Record<string, unknown>
  content?: { type: string; text?: string }[]
}
type Interaction = {
  steps?: Step[]
  usage?: {
    total_input_tokens?: number
    total_cached_tokens?: number
    total_output_tokens?: number
    total_thought_tokens?: number
  }
}

const said = (text: string) => ({ type: 'user_input', content: [{ type: 'text', text }] })

/**
 * Lets the model look things up until it answers. Google stores nothing, so every turn resends the
 * steps so far, unchanged. `onUsage` runs after each turn and returns whether another may be paid for.
 */
export async function converse(
  env: AgentEnv,
  request: { system: string; input: string; tools: Toolbox },
  onUsage: (usage: Usage) => boolean,
): Promise<Outcome> {
  const steps: object[] = [said(request.input)]
  const lookups: Lookup[] = []
  let affordable = true
  for (let turn = 1; ; turn++) {
    const last = turn >= MAX_TURNS || !affordable
    if (last) steps.push(said('No more lookups are possible. Answer with what you have found.'))
    const result = await interact(env, {
      input: steps,
      tools: request.tools.definitions,
      system_instruction: request.system,
      generation_config: {
        thinking_level: env.GEMINI_THINKING,
        max_output_tokens: 8192,
        tool_choice: last ? 'none' : 'auto',
      },
    })
    affordable = onUsage(usageOf(result))
    const output = result.steps ?? []
    const calls = output.filter(step => step.type === 'function_call')
    if (last || !calls.length) return { text: textOf(output), turns: turn, lookups }
    steps.push(...output)
    for (const call of calls) {
      const lookup = { name: call.name ?? '', args: call.arguments ?? {} }
      lookups.push(lookup)
      const found = request.tools.run(lookup.name, lookup.args)
      const answer = { call_id: call.id, name: call.name, result: [{ type: 'text', text: found }] }
      steps.push({ type: 'function_result', ...answer })
    }
  }
}

/** One turn. A busy model is asked again here, so an answer keeps the lookups it already made. */
async function interact(env: AgentEnv, body: object) {
  for (let attempt = 1; ; attempt++) {
    try {
      return await post(env, body)
    } catch (error) {
      if (!(error instanceof GeminiError) || !error.retryable || attempt >= TRIES) throw error
      await new Promise(done => setTimeout(done, Number(env.POLL_ACTIVE_MS) * 0.1 * attempt))
    }
  }
}

async function post(env: AgentEnv, body: object) {
  const origin = env.GEMINI_ORIGIN ?? 'https://generativelanguage.googleapis.com'
  let response: Response
  try {
    response = await fetch(`${origin}/v1beta/interactions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-goog-api-key': env.GEMINI_API_KEY ?? '' },
      body: JSON.stringify({ model: env.GEMINI_MODEL, store: false, ...body }),
      signal: AbortSignal.timeout(TIMEOUT_MS),
    })
  } catch (error) {
    throw new GeminiError(error instanceof Error ? error.name : 'network error', true)
  }
  if (!response.ok) {
    await response.body?.cancel()
    throw new GeminiError(
      `HTTP ${response.status}`,
      response.status === 429 || response.status >= 500,
    )
  }
  return response.json<Interaction>()
}

function textOf(steps: Step[]) {
  return steps
    .filter(step => step.type === 'model_output')
    .flatMap(step => step.content ?? [])
    .map(part => part.text ?? '')
    .join('')
    .trim()
}

function usageOf({ usage }: Interaction): Usage {
  const input = usage?.total_input_tokens ?? 0
  const cached = usage?.total_cached_tokens ?? 0
  const output = (usage?.total_output_tokens ?? 0) + (usage?.total_thought_tokens ?? 0)
  const cost = (input - cached) * PRICE.input + cached * PRICE.cached + output * PRICE.output
  return { usd: cost / 1_000_000, input, cached, output }
}
