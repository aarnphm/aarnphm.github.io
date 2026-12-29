import { ToolError } from './tool'

/**
 * Fetches and reads a response within `ms`. A pending timer keeps a Durable Object awake and
 * billed, and AbortSignal.timeout cannot be cleared, so this one is cleared as soon as `read` ends.
 */
export async function timedFetch<T>(
  url: string,
  init: RequestInit,
  ms: number,
  read: (response: Response) => T | Promise<T>,
): Promise<T> {
  const controller = new AbortController()
  const timer = setTimeout(
    () => controller.abort(new DOMException('timed out', 'TimeoutError')),
    ms,
  )
  let response: Response | undefined
  try {
    response = await fetch(url, { ...init, signal: controller.signal })
    return await read(response)
  } finally {
    clearTimeout(timer)
    if (response && !response.bodyUsed) await response.body?.cancel().catch(() => {})
  }
}

/** Reads a response, and gives up as soon as it is larger than the limit. */
export async function readBody(response: Response, limit: number) {
  const chunks: Uint8Array[] = []
  let size = 0
  for await (const chunk of (response.body ?? []) as unknown as AsyncIterable<Uint8Array>) {
    size += chunk.length
    if (size > limit) throw new ToolError('it is too large')
    chunks.push(chunk)
  }
  return new Blob(chunks as BlobPart[])
}
