import type { Source } from './answer/links'
import type { AnswerPurpose, Budget, HelperPurpose, MeterKey, Variant } from './budget'
import type { AgentEnv } from './env'
import type { Toolbox } from './tool'
import { record } from './events'
import { timedFetch } from './http'

/**
 * The models a personality may use: list price in USD per million tokens, and the thinking levels
 * each one accepts. Thought tokens bill as output, and cached input costs a twentieth.
 */
export const MODELS: Record<string, { input: number; output: number; thinking: string[] }> = {
  'gemini-helium': {
    input: 1.5,
    output: 7.5,
    thinking: ['minimal', 'low', 'medium', 'high', 'xhigh'],
  },
  'gemini-4-hydrogen': { input: 1.5, output: 7.5, thinking: ['low', 'medium', 'high', 'xhigh'] },
  'gemini-4-neon': { input: 3, output: 15, thinking: ['low', 'medium', 'high', 'xhigh'] },
  'gemini-4-carbon': { input: 4, output: 20, thinking: ['low', 'medium', 'high'] },
}
const CACHED_SHARE = 0.05
/** Per search. The first 5,000 a month are free, but counting them all keeps the limit safe. */
const SEARCH_USD = 0.014
const TIMEOUT_MS = 45_000
/** Room for high thinking, which "ultrathink" asks for. One step takes about 20 seconds, not 4. */
const HARD = { tokens: 32_768, timeout: 120_000, ms: 180_000 }
const MAX_TURNS = 10
/** After this long the model has to answer with what it has. */
const MAX_MS = 60_000
const TRIES = 3
/** A primer only saves money, so an answer does not wait long for one. */
const PRIMER_TIMEOUT_MS = 15_000

export class GeminiError extends Error {
  constructor(
    message: string,
    readonly retryable: boolean,
  ) {
    super(message)
  }
}

export class BudgetError extends GeminiError {
  constructor() {
    super('There is not enough budget left for that request.', false)
  }
}

export type Usage = { usd: number; input: number; cached: number; output: number }
export type Lookup = { name: string; args: Record<string, unknown> }
export type Outcome = {
  text: string
  turns: number
  lookups: Lookup[]
  /** Milliseconds each turn took Gemini. */
  timings: number[]
  /** Web pages Google ties the answer to, and what was searched for them. */
  citations: Source[]
  searches: string[]
}

type Step = {
  type: string
  id?: string
  name?: string
  arguments?: Record<string, unknown>
  content?: {
    type: string
    text?: string
    annotations?: { type: string; url?: string; title?: string }[]
  }[]
  result?: { url: string; status: string }[]
}
type Interaction = {
  steps?: Step[]
  usage?: {
    total_input_tokens?: number
    total_cached_tokens?: number
    total_output_tokens?: number
    total_thought_tokens?: number
    total_tool_use_tokens?: number
    grounding_tool_count?: { type: string; count: number }[]
  }
}

const said = (text: string) => ({ type: 'user_input', content: [{ type: 'text', text }] })

/** Every call is charged to the budget here, so no caller has to remember it. */
export class Gemini {
  readonly model: string
  readonly thinking: string
  readonly spent: Usage = { usd: 0, input: 0, cached: 0, output: 0 }

  constructor(
    private env: AgentEnv,
    private budget: Budget,
    settings: { model: string | null; thinking: string | null } = { model: null, thinking: null },
  ) {
    this.model = settings.model ?? env.GEMINI_MODEL
    this.thinking = settings.thinking ?? env.GEMINI_THINKING
  }

  /**
   * Lets the model look things up until it answers. Google stores nothing, so every turn resends
   * the steps so far, unchanged.
   */
  async converse(request: {
    system: string
    /** An earlier exchange that this one continues. */
    before: object[]
    input: string
    tools: Toolbox
    ultra: boolean
    purpose: AnswerPurpose
    variant: Variant
    onStart?: () => Promise<void>
  }): Promise<Outcome> {
    const thinking = request.ultra && this.thinking !== 'xhigh' ? 'high' : this.thinking
    const hard = thinking === 'high' || thinking === 'xhigh'
    const effort = hard ? HARD : { tokens: 8192, timeout: TIMEOUT_MS, ms: MAX_MS }
    const steps: object[] = [...request.before, said(request.input)]
    const lookups: Lookup[] = []
    const searches: string[] = []
    const timings: number[] = []
    const began = Date.now()
    const baseSize = JSON.stringify([request.system, request.tools.definitions]).length
    const allowance = () => this.estimate(baseSize + JSON.stringify(steps).length, effort.tokens)
    const finish = this.reserve(request.purpose, allowance())
    try {
      for (let turn = 1; ; turn++) {
        const late = turn >= MAX_TURNS || Date.now() - began > effort.ms
        const estimate = allowance()
        const last = late || !this.budget.fits(estimate)
        if (last) steps.push(said('No more lookups are possible. Answer with what you have found.'))
        // Exchange the original hold for the actual turn estimate synchronously.
        // A lookup can enlarge the prompt or spend more than its reservation.
        if (last) finish()
        const asked = Date.now()
        const interaction = this.interact(
          {
            input: steps,
            tools: request.tools.definitions,
            system_instruction: request.system,
            generation_config: {
              thinking_level: thinking,
              max_output_tokens: effort.tokens,
              tool_choice: last ? 'none' : 'auto',
            },
          },
          {
            purpose: request.purpose,
            model: this.model,
            thinking,
            phase: turn === 1 ? 'first' : 'followup',
            variant: request.variant,
          },
          estimate,
          effort.timeout,
        )
        // Start the optional acknowledgement only once the answer has its allowance.
        const [{ output, ms }] = await Promise.all([
          interaction.then(output => ({ output, ms: Date.now() - asked })),
          turn === 1 ? request.onStart?.() : undefined,
        ])
        timings.push(ms)
        const searched: string[] = []
        const calls = output.filter(step => step.type === 'function_call')
        for (const { type, arguments: args } of output) {
          if (type !== 'google_search_call') continue
          const queries = Array.isArray(args?.queries) ? args.queries.map(String) : []
          searched.push(...queries)
          lookups.push({ name: 'google_search', args: { queries } })
        }
        searches.push(...searched)
        record('step', { ms, searched })
        if (last || !calls.length) {
          const citations = citationsOf(output)
          return { text: textOf(output), turns: turn, lookups, timings, searches, citations }
        }
        steps.push(...output)
        const results = calls.map(async call => {
          const lookup = { name: call.name ?? '', args: call.arguments ?? {} }
          lookups.push(lookup)
          const started = Date.now()
          const text = await request.tools.run(lookup.name, lookup.args).catch(error => {
            if (error instanceof BudgetError) return 'Error: ' + error.message
            throw error
          })
          const failed = text.startsWith('Error: ')
          record('tool', { tool: lookup.name, ms: Date.now() - started, failed, args: lookup.args })
          const result = [{ type: 'text', text }]
          return { type: 'function_result', call_id: call.id, name: call.name, result }
        })
        steps.push(...(await Promise.all(results)))
      }
    } finally {
      finish()
    }
  }

  /**
   * Sends the start of later conversations once, and returns the steps they have to begin with.
   * Everything but the input must be the same as in `converse`, or nothing is reused.
   */
  async prime(request: { system: string; tools: object[]; text: string }) {
    const input = said(request.text)
    const body = {
      input: [input],
      tools: request.tools,
      system_instruction: request.system,
      generation_config: {
        thinking_level: this.thinking,
        max_output_tokens: 8192,
        tool_choice: 'auto',
      },
    }
    const reply = await this.interact(
      body,
      {
        purpose: 'primer',
        model: this.model,
        thinking: this.thinking,
        phase: 'single',
        variant: 'single',
      },
      this.estimate(JSON.stringify(body).length, 8192),
      PRIMER_TIMEOUT_MS,
      1,
    )
    // A lookup would need a result, so only a finished reply can be continued.
    const finished = textOf(reply) && !reply.some(step => step.type === 'function_call')
    return finished ? [input, ...reply] : null
  }

  /** One question with no memory and no access to the chat. */
  async ask(request: {
    purpose: HelperPurpose
    system: string
    parts: object[]
    tools?: object[]
    thinking?: string
  }) {
    const thinking = request.thinking ?? 'low'
    const body = {
      input: [{ type: 'user_input', content: request.parts }],
      system_instruction: request.system,
      generation_config: { thinking_level: thinking, max_output_tokens: 8192 },
      ...(request.tools ? { tools: request.tools } : {}),
    }
    // Input bytes for multimedia are not model tokens. Reserve for text and the full output allowance;
    // the observed usage, including media/grounding, always replaces the estimate on settlement.
    const chars = JSON.stringify(body, (key, value: unknown) =>
      key === 'data' ? '' : value,
    ).length
    const steps = await this.interact(
      body,
      { purpose: request.purpose, model: this.model, thinking, phase: 'single', variant: 'single' },
      this.estimate(chars, 8192),
    )
    return { text: textOf(steps), steps }
  }

  private estimate(chars: number, output: number) {
    const price = MODELS[this.model] ?? MODELS['gemini-4-carbon']!
    return ((chars / 3) * price.input + output * price.output) / 1_000_000
  }

  private reserve(purpose: MeterKey['purpose'], estimate: number) {
    const release = this.budget.reserve(purpose, estimate)
    if (!release) throw new BudgetError()
    return release
  }

  /** One turn. A busy model is asked again here, so an answer keeps the lookups it already made. */
  private async interact(
    body: object,
    key: MeterKey,
    estimate: number,
    timeout = TIMEOUT_MS,
    tries = TRIES,
  ) {
    for (let attempt = 1; ; attempt++) {
      const release = this.reserve(key.purpose, estimate)
      try {
        const complete = this.budget.begin(key)
        const result = await this.post(body, timeout)
        const usage = usageOf(result, this.model)
        complete(
          usage,
          result.usage?.total_input_tokens !== undefined &&
            result.usage.total_output_tokens !== undefined,
        )
        for (const key of ['usd', 'input', 'cached', 'output'] as const) {
          this.spent[key] += usage[key]
        }
        return result.steps ?? []
      } catch (error) {
        if (!(error instanceof GeminiError) || !error.retryable || attempt >= tries) throw error
      } finally {
        release()
      }
      await new Promise(done => setTimeout(done, Number(this.env.POLL_ACTIVE_MS) * 0.1 * attempt))
    }
  }

  private async post(body: object, timeout: number) {
    const origin = this.env.GEMINI_ORIGIN ?? 'https://generativelanguage.googleapis.com'
    const request = {
      method: 'POST',
      headers: {
        'content-type': 'application/json',
        'x-goog-api-key': this.env.GEMINI_API_KEY ?? '',
      },
      body: JSON.stringify({ model: this.model, store: false, ...body }),
    }
    try {
      return await timedFetch(`${origin}/v1beta/interactions`, request, timeout, response => {
        const { ok, status } = response
        if (!ok) throw new GeminiError(`HTTP ${status}`, status === 429 || status >= 500)
        return response.json<Interaction>()
      })
    } catch (error) {
      if (error instanceof GeminiError) throw error
      // Also a reply that is cut off or is not JSON.
      throw new GeminiError(error instanceof Error ? error.name : 'network error', true)
    }
  }
}

function textOf(steps: Step[]) {
  return steps
    .filter(step => step.type === 'model_output')
    .flatMap(step => step.content ?? [])
    .map(part => part.text ?? '')
    .join('')
    .trim()
}

function citationsOf(steps: Step[]) {
  return steps
    .flatMap(step => step.content ?? [])
    .flatMap(part => part.annotations ?? [])
    .filter(note => note.type === 'url_citation')
    .map(({ url = '', title = '' }) => ({ url, title: title || url }))
}

function usageOf({ usage }: Interaction, model: string) {
  // A model without a price here is charged like the dearest one, so the budget still holds.
  const price = MODELS[model] ?? MODELS['gemini-4-carbon']!
  const input = (usage?.total_input_tokens ?? 0) + (usage?.total_tool_use_tokens ?? 0)
  const searches = (usage?.grounding_tool_count ?? []).reduce((sum, tool) => sum + tool.count, 0)
  const cached = usage?.total_cached_tokens ?? 0
  const output = (usage?.total_output_tokens ?? 0) + (usage?.total_thought_tokens ?? 0)
  const cost = (input - cached + cached * CACHED_SHARE) * price.input + output * price.output
  return {
    usd: cost / 1_000_000 + searches * SEARCH_USD,
    input,
    cached,
    output,
    searches,
    tool: usage?.total_tool_use_tokens ?? 0,
    thought: usage?.total_thought_tokens ?? 0,
  }
}
