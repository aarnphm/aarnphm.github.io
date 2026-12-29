import type { AgentEnv } from './env'

/** Helium list price in USD per million tokens. Thought tokens bill as output. */
const PRICE = { input: 1.5, cached: 0.075, output: 7.5 }
const TIMEOUT_MS = 45_000

export class GeminiError extends Error {
  constructor(
    message: string,
    readonly retryable: boolean,
  ) {
    super(message)
  }
}

/** The only thing the model can change, and only ever for the person asking. */
const SAVE_NICKNAME = {
  type: 'function',
  name: 'save_nickname',
  description:
    'Saves what the person asking wants to be called from now on. Call it only when they ask for that themselves. It cannot rename anyone else.',
  parameters: {
    type: 'object',
    properties: {
      nickname: {
        type: 'string',
        description: 'The nickname, or an empty string to go back to their full name.',
      },
    },
    required: ['nickname'],
  },
}

export type Answer = {
  /** Set when the model asked to save a nickname. Empty means remove it. */
  nickname: string | null
  text: string
  usd: number
  input: number
  cached: number
  output: number
}

type Interaction = {
  steps?: {
    type: string
    name?: string
    arguments?: { nickname?: unknown }
    content?: { type: string; text?: string }[]
  }[]
  usage?: {
    total_input_tokens?: number
    total_cached_tokens?: number
    total_output_tokens?: number
    total_thought_tokens?: number
  }
}

/** One stateless turn. */
export async function generate(env: AgentEnv, input: string, system: string, canRename: boolean) {
  const origin = env.GEMINI_ORIGIN ?? 'https://generativelanguage.googleapis.com'
  let response: Response
  try {
    response = await fetch(`${origin}/v1beta/interactions`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'x-goog-api-key': env.GEMINI_API_KEY ?? '' },
      body: JSON.stringify({
        model: env.GEMINI_MODEL,
        input,
        store: false,
        generation_config: { thinking_level: env.GEMINI_THINKING, max_output_tokens: 8192 },
        system_instruction: system,
        ...(canRename ? { tools: [SAVE_NICKNAME] } : {}),
      }),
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
  const result = await response.json<Interaction>()
  const text = (result.steps ?? [])
    .filter(step => step.type === 'model_output')
    .flatMap(step => step.content ?? [])
    .map(part => part.text ?? '')
    .join('')
    .trim()
  const call = result.steps?.find(
    step => step.type === 'function_call' && step.name === SAVE_NICKNAME.name,
  )
  const nickname = call ? String(call.arguments?.nickname ?? '') : null
  const input_ = result.usage?.total_input_tokens ?? 0
  const cached = result.usage?.total_cached_tokens ?? 0
  const output =
    (result.usage?.total_output_tokens ?? 0) + (result.usage?.total_thought_tokens ?? 0)
  const usd =
    ((input_ - cached) * PRICE.input + cached * PRICE.cached + output * PRICE.output) / 1_000_000
  return { nickname, text, usd, input: input_, cached, output } satisfies Answer
}
