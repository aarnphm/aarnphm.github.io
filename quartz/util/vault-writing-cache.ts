import { readFileSync } from 'node:fs'
import type { VaultWriting } from './vault-writing'
import { joinSegments, QUARTZ } from './path'

export const vaultWritingCachePath = joinSegments(QUARTZ, '.quartz-cache', 'vault-writing.json')

/** Nothing until `pnpm writing:sync` has run on this machine. */
export function loadVaultWriting(): VaultWriting | null {
  try {
    return JSON.parse(readFileSync(vaultWritingCachePath, 'utf8'))
  } catch (error) {
    if (error instanceof Error && 'code' in error && error.code === 'ENOENT') return null
    throw error
  }
}
