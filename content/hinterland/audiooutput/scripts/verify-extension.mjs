// Run with an installed Playwright and full Chromium, not chromium-headless-shell.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import {
  cpSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from 'node:fs'
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'

const { chromium } = createRequire(import.meta.url)('playwright')
const extension = resolve(process.argv[2] ?? 'Extension')
const executable = resolve(process.argv[3] ?? 'dist/Audio Output.app/Contents/MacOS/AudioOutput')
const artifacts = resolve(
  import.meta.dirname,
  '../../../../docs/verification/audiooutput/artifacts',
)
mkdirSync(artifacts, { recursive: true })
const home = mkdtempSync(join(artifacts, 'chromium-'))
const profile = join(home, 'profile')
const bundled = executable.endsWith('/Contents/MacOS/AudioOutput')
const bridge = join(home, bundled ? 'Audio Output.app/Contents/MacOS/AudioOutput' : 'AudioOutput')
const state = join(home, 'Library/Application Support/AudioOutput')
const config = join(state, 'sites.json')
const status = join(state, 'status-music.youtube.com.json')
const id = 'pddjkaeooipfmdndkgbfjdadaiamfkkc'
const name = 'xyz.aarnphm.audiooutput'

function hosts() {
  return execFileSync('/bin/ps', ['-Aww', '-o', 'pid=,command='], { encoding: 'utf8' })
    .split('\n')
    .filter(line => line.includes(`${bridge} --native-host`))
    .map(line => parseInt(line, 10))
}

function publish(enabled) {
  const rule = {
    id: 'music.youtube.com',
    name: 'Probe',
    outputUID: '',
    outputName: 'Normal output',
  }
  const sites = statSync(config, { throwIfNoEntry: false })
    ? JSON.parse(readFileSync(config, 'utf8')).sites
    : [{ ...rule, volume: 1.65 }]
  writeFileSync(config, JSON.stringify({ enabled, sites }))
}

async function until(label, ready) {
  const deadline = Date.now() + 15000
  while (!ready()) {
    assert(Date.now() < deadline, `${label}: timed out; native hosts: ${hosts()}`)
    await delay(200)
  }
  console.log('PASS:', label)
}

async function verifyVolume(player) {
  const observer = await context.newPage()
  await observer.goto(`chrome-extension://${id}/popup.html`)
  await player.bringToFront()
  await observer.setViewportSize({ width: 320, height: 165 })
  await observer.reload()
  const slider = observer.getByRole('slider', { name: 'Software volume' })
  await slider.waitFor({ timeout: 5000 })
  for (const colorScheme of ['light', 'dark']) {
    await observer.emulateMedia({ colorScheme })
    assert(await observer.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
    await observer.screenshot({ path: join(artifacts, `site-volume-${colorScheme}.png`) })
  }
  const worker = context.serviceWorkers()[0]
  await worker.evaluate(() => chrome.action.openPopup())
  await observer.waitForFunction(
    () => {
      const [view] = chrome.extension.getViews({ type: 'popup' })
      return view?.document.querySelector('input[type=range]')?.value === '165'
    },
    null,
    { timeout: 5000 },
  )
  const saved = () => JSON.parse(readFileSync(config, 'utf8')).sites
  const initial = saved()
  for (const percent of [0, 300, 65, 100]) {
    const display = await observer.evaluate(value => {
      const [view] = chrome.extension.getViews({ type: 'popup' })
      const slider = view.document.querySelector('input[type=range]')
      if (value === 100) view.document.querySelector('#reset').click()
      else {
        slider.valueAsNumber = value
        slider.dispatchEvent(new view.Event('input', { bubbles: true }))
        slider.dispatchEvent(new view.Event('change', { bubbles: true }))
      }
      return slider.getAttribute('aria-valuetext')
    }, percent)
    assert.equal(display, `${percent}%`)
    await until(`popup saves ${percent}%`, () => saved()[0].volume === percent / 100)
    assert.deepEqual(saved(), [{ ...initial[0], volume: percent / 100 }, ...initial.slice(1)])
    await until(
      `player applies ${percent}%`,
      () => JSON.parse(readFileSync(status, 'utf8')).detail === `Normal output · ${percent}%`,
    )
  }
  await observer.evaluate(() => {
    const [view] = chrome.extension.getViews({ type: 'popup' })
    const slider = view.document.querySelector('input[type=range]')
    for (const step of [110, 125, 145, 165]) {
      slider.valueAsNumber = step
      slider.dispatchEvent(new view.Event('input', { bubbles: true }))
    }
    view.close()
  })
  await until('closing the popup saves the last drag step', () => saved()[0].volume === 1.65)
  await observer.close()
}

let context
let heartbeat
try {
  mkdirSync(state, { recursive: true })
  mkdirSync(join(profile, 'NativeMessagingHosts'), { recursive: true })
  // macOS rejects a signed executable separated from its bundle's Info.plist.
  if (bundled)
    cpSync(resolve(executable, '../../..'), join(home, 'Audio Output.app'), { recursive: true })
  else cpSync(executable, bridge)
  const launcher = join(home, 'native-host')
  writeFileSync(launcher, `#!/bin/sh\nexec "${bridge}" --native-host "$@"\n`, { mode: 0o755 })
  const manifest = {
    name,
    description: 'Isolated Audio Output check',
    type: 'stdio',
    path: launcher,
    allowed_origins: [`chrome-extension://${id}/`],
  }
  writeFileSync(join(profile, 'NativeMessagingHosts', `${name}.json`), JSON.stringify(manifest))
  publish(true)
  utimesSync(config, 1, 1) // Stale heartbeat after an unclean desktop exit.
  context = await chromium.launchPersistentContext(profile, {
    channel: 'chromium',
    env: { ...process.env, HOME: home, CFFIXED_USER_HOME: home },
    args: [
      `--disable-extensions-except=${extension}`,
      `--load-extension=${extension}`,
      '--autoplay-policy=no-user-gesture-required',
    ],
  })
  await context.route('https://music.youtube.com/**', route =>
    route.fulfill({ contentType: 'text/html', body: '<title>Player</title><audio></audio>' }),
  )
  const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'))
  assert.equal(worker.url(), `chrome-extension://${id}/background.js`)
  await delay(3500)
  assert.deepEqual(hosts(), [], 'No helper should run without a player')
  console.log('PASS: idle browser has no native host')
  const popup = await context.newPage()
  await popup.goto(`chrome-extension://${id}/popup.html`)
  const reply = await popup.evaluate(() => chrome.runtime.sendMessage({ type: 'bridge-status' }))
  assert(reply.configuration, reply.error)
  assert.equal(reply.configuration.enabled, false)
  assert.equal(reply.configuration.sites[0].name, 'Probe')
  await worker.evaluate(() => chrome.action.openPopup())
  await popup.waitForFunction(() => chrome.extension.getViews({ type: 'popup' }).length === 1)
  const names = Array.from({ length: 8 }, (_, i) => `player${i}.test`)
  const replies = await popup.evaluate(names => {
    const [view] = chrome.extension.getViews({ type: 'popup' })
    return Promise.all(
      names.map(host => view.chrome.runtime.sendMessage({ type: 'subscribe', host })),
    )
  }, names)
  assert(replies.every(result => result.connected))
  const saved = JSON.parse(readFileSync(config, 'utf8'))
  assert.deepEqual(saved.sites.map(site => site.id).sort(), ['music.youtube.com', ...names])
  assert.equal(saved.enabled, false, 'Adding sites must not revive stale routing')
  console.log('PASS: concurrent subscriptions persist without reactivating routing')
  await popup.evaluate(() => chrome.extension.getViews({ type: 'popup' })[0].close())
  await popup.close()
  await until('popup request releases the helper', () => hosts().length === 0)
  const first = await context.newPage()
  await first.goto('https://music.youtube.com/')
  await first.evaluate(() => {
    const audio = document.querySelector('audio')
    const wav = Uint8Array.fromBase64(
      'UklGRiYAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQIAAAAAAA==',
    )
    audio.src = URL.createObjectURL(new Blob([wav], { type: 'audio/wav' }))
  })
  await delay(2000)
  assert.deepEqual(hosts(), [], 'Disabled routing should release the helper')
  console.log('PASS: disabled routing has no persistent native host')
  publish(true)
  heartbeat = setInterval(() => publish(true), 2000)
  const reported = () => statSync(status, { throwIfNoEntry: false })?.mtimeMs ?? 0
  await until('routing resumes on the open player', () => reported() > 0 && hosts().length === 1)
  const [pid] = hosts()
  await verifyVolume(first)
  const second = await context.newPage()
  await second.goto('https://music.youtube.com/')
  await first.close()
  await delay(3000)
  assert.deepEqual(hosts(), [pid], 'Players must share one helper until the last one disconnects')
  const lastReport = reported()
  process.kill(pid, 'SIGTERM')
  await until(
    'automatic recovery after host exit',
    () => reported() > lastReport && hosts().length === 1,
  )
  clearInterval(heartbeat)
  publish(false)
  await until('pause or quit releases the helper', () => hosts().length === 0)
  await second.close()
  publish(true)
  heartbeat = setInterval(() => publish(true), 2000)
  await delay(11500)
  assert.deepEqual(hosts(), [], 'An idle retry must not outlive the last player')
  console.log('PASS: closing the last player cancels reconnection')
  const third = await context.newPage()
  await third.goto('https://music.youtube.com/')
  await until('opening a player starts a new helper', () => hosts().length === 1)
  await third.close()
  await until('closing the last active player releases the helper', () => hosts().length === 0)
} finally {
  clearInterval(heartbeat)
  await context?.close()
  rmSync(home, { recursive: true, force: true })
}
