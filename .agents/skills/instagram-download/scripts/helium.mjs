import { globSync, statSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { homedir } from 'node:os'
import { dirname, join } from 'node:path'

const executablePath = '/Applications/Helium.app/Contents/MacOS/Helium'

function cachedChromium() {
  const cache = process.env.npm_config_cache || join(homedir(), '.npm')
  const packages = globSync(join(cache, '_npx/*/node_modules/playwright-core/package.json'))
  packages.sort((a, b) => statSync(b).mtimeMs - statSync(a).mtimeMs)
  packages.push(
    join(
      homedir(),
      '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright-core/package.json',
    ),
  )
  const require = createRequire(import.meta.url)
  for (const file of packages) {
    try {
      return require(dirname(file)).chromium
    } catch (error) {
      if (error.code !== 'MODULE_NOT_FOUND') throw error
    }
  }
  throw new Error('No cached playwright-core found in the npx or Codex runtime cache')
}

export async function withInstagramPost(input, inspect) {
  const url = new URL(input)
  const match = url.pathname.match(/^\/(p|reels?)\/([\w-]+)\/?$/)
  if (!['instagram.com', 'www.instagram.com'].includes(url.hostname) || !match) {
    throw new Error('Expected an Instagram post or reel URL')
  }
  const source = `https://www.instagram.com/${match[1] === 'p' ? 'p' : 'reel'}/${match[2]}/`
  const browser = await cachedChromium().launch({ executablePath, headless: true })
  try {
    const page = await browser.newPage()
    const streams = new Set()
    // DASH requests can start before the player appears in the DOM.
    page.on('response', response => {
      if (!response.ok()) return
      const media = new URL(response.url())
      const type = response.headers()['content-type']
      if (!/^(audio|video)\//.test(type) && !media.pathname.endsWith('.mp4')) return
      media.searchParams.delete('bytestart')
      media.searchParams.delete('byteend')
      streams.add(media.href)
    })
    await page.goto(source, { waitUntil: 'domcontentloaded' })
    return await inspect({ page, source, streams })
  } finally {
    await browser.close()
  }
}

if (import.meta.main) {
  const [, , input, output] = process.argv
  if (!input || !output) throw new Error('Usage: node helium.mjs POST_URL inventory.json')
  await withInstagramPost(input, async ({ page, source, streams }) => {
    if (source.includes('/reel/')) {
      await page.waitForFunction(() =>
        [...document.querySelectorAll('video')].some(v => v.readyState >= 2),
      )
    } else {
      await page.waitForLoadState('load')
    }
    const players = await page
      .locator('video')
      .evaluateAll(videos =>
        videos.map(v => ({ src: v.currentSrc, duration: v.duration, width: v.videoWidth })),
      )
    const images = await page
      .locator('article img, main img')
      .evaluateAll(items =>
        items.map(img => ({
          src: img.currentSrc,
          width: img.naturalWidth,
          height: img.naturalHeight,
        })),
      )
    const inventory = { source, title: await page.title(), players, images, streams: [...streams] }
    writeFileSync(output, JSON.stringify(inventory, null, 2), { flag: 'wx', mode: 0o600 })
    console.log(source, { players: players.length, images: images.length, streams: streams.size })
  })
}
