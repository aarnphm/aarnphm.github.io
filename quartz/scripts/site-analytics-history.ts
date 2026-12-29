import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { parseArgs } from 'node:util'
import {
  ALL_DAYS,
  historySql,
  plausibleHistory,
  rowsWithin,
  type DayRange,
  type PlausibleExport,
} from './site-analytics-history/plausible'

/**
 * Sets up the D1 database behind /stats and loads Plausible's exports into it (docs/site-analytics.md).
 *
 *   import <zip> <zip>   create and bind the database if needed, migrate it, replace the import
 *     --since DAY        only the days from DAY, and
 *     --before DAY       only the days before DAY, to load the history in parts
 *   migrate [--local]    apply migrations; does nothing until `import` has bound the database
 */

const DATABASE = 'SITE_ANALYTICS_HISTORY'
const CONFIG = 'wrangler.toml'
// Ignored by git: the repository is public and these are the site's numbers.
const WORK_DIR = '.quartz-cache/site-analytics'

const wrangler = (...args: string[]) =>
  execFileSync('pnpm', ['exec', 'wrangler', ...args], { stdio: 'inherit' })

const isBound = () => readFileSync(CONFIG, 'utf8').includes(`binding = "${DATABASE}"`)

function databaseId(): string | undefined {
  const list = execFileSync('pnpm', ['exec', 'wrangler', 'd1', 'list', '--json'], {
    encoding: 'utf8',
    stdio: ['inherit', 'pipe', 'inherit'],
  })
  const databases = JSON.parse(list.slice(list.indexOf('['))) as { name: string; uuid: string }[]
  return databases.find(({ name }) => name === DATABASE)?.uuid
}

function signedInDatabaseId(): string | undefined {
  try {
    return databaseId()
  } catch {
    wrangler('login')
    return databaseId()
  }
}

function bindDatabase() {
  let id = signedInDatabaseId()
  if (!id) {
    execFileSync('pnpm', ['exec', 'wrangler', 'd1', 'create', DATABASE], {
      stdio: ['ignore', 'pipe', 'inherit'],
    })
    id = databaseId()
  }
  if (!id) throw new Error(`could not create the D1 database ${DATABASE}`)
  const config = readFileSync(CONFIG, 'utf8').trimEnd()
  writeFileSync(
    CONFIG,
    `${config}

# Daily history behind /stats: the Plausible import and the nightly rollup (docs/site-analytics.md).
[[d1_databases]]
binding = "${DATABASE}"
database_name = "${DATABASE}"
database_id = "${id}"
migrations_dir = "migrations/site-analytics"
`,
  )
  console.log(`bound ${DATABASE} in ${CONFIG}`)
}

function openExport(zip: string): PlausibleExport {
  const entries = execFileSync('unzip', ['-Z1', zip], { encoding: 'utf8' }).split('\n')
  return {
    name: path.basename(zip),
    read(report) {
      const entry = entries.find(name =>
        new RegExp(`(^|/)imported_${report}_\\d+_\\d+\\.csv$`).test(name),
      )
      if (!entry) throw new Error(`${path.basename(zip)} has no ${report} report`)
      return execFileSync('unzip', ['-p', zip, entry], { encoding: 'utf8', maxBuffer: 1 << 30 })
    },
  }
}

const migrate = (target: '--local' | '--remote') =>
  wrangler('d1', 'migrations', 'apply', DATABASE, target)

const { positionals, values } = parseArgs({
  allowPositionals: true,
  options: { local: { type: 'boolean' }, since: { type: 'string' }, before: { type: 'string' } },
})
const [command, ...zips] = positionals

function dayOption(name: keyof DayRange): string {
  const day = values[name] ?? ALL_DAYS[name]
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) throw new Error(`--${name} needs a day such as 2026-01-01`)
  return day
}

if (command === 'migrate') {
  if (isBound()) migrate(values.local ? '--local' : '--remote')
  else console.log(`${DATABASE} is not bound yet; /stats reads Analytics Engine alone`)
} else if (command === 'import' && zips.length === 2) {
  const range = { since: dayOption('since'), before: dayOption('before') }
  const history = plausibleHistory(zips.map(openExport))
  const rows = rowsWithin(history, range)
  if (!rows.length) throw new Error('the exports have no days in that range')
  console.log(`${rows.length} rows to write; the free Workers plan allows 100000 a day`)
  if (!isBound()) bindDatabase()
  migrate('--remote')
  mkdirSync(WORK_DIR, { recursive: true })
  const file = path.join(WORK_DIR, 'plausible.sql')
  writeFileSync(file, historySql(history, range))
  try {
    wrangler('d1', 'execute', DATABASE, '--remote', '--yes', '--file', file)
  } finally {
    rmSync(file)
  }
  const days = new Set(rows.map(row => row.day))
  console.log(`loaded ${rows.length} rows for ${days.size} days; deploy to show them on /stats`)
} else {
  console.error(
    'usage: site-analytics-history.ts import <apex.zip> <all-hosts.zip> [--since DAY] [--before DAY] | migrate',
  )
  process.exitCode = 1
}
