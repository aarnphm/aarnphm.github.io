/** Something could not be opened. The message is sent to the model. */
export class ReadError extends Error {}

/** Reads a response, and gives up as soon as it is larger than the limit. */
export async function readBody(response: Response, limit: number) {
  const chunks: Uint8Array[] = []
  let size = 0
  for await (const chunk of (response.body ?? []) as unknown as AsyncIterable<Uint8Array>) {
    size += chunk.length
    if (size > limit) throw new ReadError('it is too large')
    chunks.push(chunk)
  }
  return new Blob(chunks as BlobPart[])
}
