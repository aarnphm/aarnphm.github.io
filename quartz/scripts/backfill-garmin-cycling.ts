import fs from 'node:fs/promises'
import { join } from 'node:path'
import { readGarminConnectSession } from '../util/garmin-session'
import { QUARTZ } from '../util/path'
import { readStravaCacheFile, stravaCachePath } from '../util/strava-cache-file'
import { isRecord } from '../util/type-guards'
import { unattempted } from './garmin-cycling/attempts'
import { planCycling } from './garmin-cycling/plan'
import { prepareRecordings } from './garmin-cycling/recordings'
import { recoverSharing } from './garmin-cycling/sharing'
import { liveActivities, transfer } from './garmin-cycling/transfer'
import {
  readActivityBridgeLedger,
  readActivityBridgeWahooActivities,
} from './sync-activity-providers'

const dir = join(QUARTZ, '.quartz-cache', 'garmin-cycling')

async function sync(mode: 'preview' | '--write' | '--recover', signal: AbortSignal) {
  const session = await readGarminConnectSession()
  if (mode !== 'preview') await recoverSharing(session, dir)
  if (mode === '--recover') {
    console.log('[cycling] no pending import or sharing restoration')
    return
  }
  const live = await liveActivities(session)
  const wahoo = await readActivityBridgeWahooActivities()
  const strava = await readStravaCacheFile(stravaCachePath)
  if (!strava) throw new Error('Run pnpm strava:sync before cycling backfill')
  if (!live.length) throw new Error('No live Garmin history; verify the signed-in account')
  const plans = planCycling(
    wahoo,
    Object.values(strava.activities),
    live,
    await readActivityBridgeLedger(),
  )
  const count = plans.filter(p => p.wahoo).length
  console.log(
    `[cycling] ${live.filter(a => a.sport === 'bike').length} live Garmin rides; ${plans.length} missing (${count} Wahoo, ${plans.length - count} Strava-only)`,
  )
  if (mode === 'preview') {
    for (const p of plans)
      console.log(`[cycling] preview ${p.wahoo?.id ?? 'strava:' + p.strava?.id}`)
    return
  }
  if (!plans.length) return
  const files = await prepareRecordings(await unattempted(dir, plans), strava)
  await transfer(session, dir, files, live, signal)
}

async function main() {
  const args = process.argv.slice(2)
  if (args.length === 0) return sync('preview', new AbortController().signal)
  if (args.length !== 1 || (args[0] !== '--write' && args[0] !== '--recover'))
    throw new Error('Usage: pnpm garmin:backfill-cycling [--write|--recover]')
  const controller = new AbortController()
  const stop = () => controller.abort(new Error('Cycling sync interrupted'))
  process.on('SIGINT', stop)
  process.on('SIGTERM', stop)
  // Publish this PID before checking contenders. Stale claims from a killed process
  // do not prevent the next write run from restoring Activities.
  await fs.mkdir(dir, { recursive: true, mode: 0o700 })
  const claim = join(dir, process.pid + '.lock')
  await fs.writeFile(claim, '', { mode: 0o600 })
  try {
    for (const name of await fs.readdir(dir)) {
      if (!/^\d+\.lock$/.test(name) || name === process.pid + '.lock') continue
      try {
        process.kill(Number.parseInt(name, 10), 0)
      } catch (error) {
        if (isRecord(error) && error.code === 'ESRCH') continue
        throw error
      }
      throw new Error('Another Garmin cycling sync is active')
    }
    await sync(args[0], controller.signal)
  } finally {
    await fs.unlink(claim)
    process.off('SIGINT', stop)
    process.off('SIGTERM', stop)
  }
}

main().catch(error => {
  console.error('[cycling]', error instanceof Error ? error.message : 'Sync failed')
  process.exitCode = 1
})
