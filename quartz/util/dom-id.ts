export function randomDomId(prefix: string): string {
  return `${prefix}-${crypto.getRandomValues(new Uint32Array(2)).join('-')}`
}
