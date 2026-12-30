import type { ChatAgent } from './agent'

export type AgentEnv = {
  CHAT: DurableObjectNamespace<ChatAgent>
  BROWSER: BrowserRun
  VERSION: WorkerVersionMetadata
  GEMINI_API_KEY?: string
  INSTAGRAM_COOKIES?: string
  INSTAGRAM_THREAD_ID?: string
  ADMIN_TOKEN?: string
  GEMINI_MODEL: string
  GEMINI_THINKING: string
  DAILY_USD: string
  /** The username of the only person who can switch the personality in the chat. */
  OWNER: string
  WEB_SEARCH: string
  TIME_ZONE: string
  POLL_ACTIVE_MS: string
  POLL_IDLE_MS: string
  BACKFILL_LIMIT: string
  /** Overridden only by the end-to-end run. */
  INSTAGRAM_ORIGIN?: string
  GEMINI_ORIGIN?: string
}
