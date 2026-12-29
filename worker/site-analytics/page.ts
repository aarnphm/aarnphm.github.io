import type { SiteAnalyticsEnv } from './env'
import { SITE_STATS_CSS } from './page-style'

/**
 * The /stats page: a shell around `components/site-stats/app.ts`, which draws it with the garden's
 * own controls. The site stylesheet brings the tokens, fonts and control skins.
 */

const ASSET_MANIFEST_PATH = '/static/scripts/asset-manifest.json'
const STYLESHEET = 'index.css'

/** Production builds put a content hash in the stylesheet's name. */
async function stylesheetPath(env: SiteAnalyticsEnv, url: URL): Promise<string> {
  const response = await env.ASSETS.fetch(new Request(new URL(ASSET_MANIFEST_PATH, url)))
  const manifest: unknown = response.ok ? await response.json().catch(() => null) : null
  const path = (manifest as Record<string, unknown> | null)?.[STYLESHEET]
  return `/${typeof path === 'string' && /^[\w./-]+\.css$/.test(path) ? path : STYLESHEET}`
}

/** Sets the theme before the first paint, from the choice darkmode.inline.ts stores. */
const THEME_SCRIPT = `(() => {
  let theme = null
  try { theme = localStorage.getItem('theme-preference') ?? localStorage.getItem('theme') } catch {}
  if (theme !== 'light' && theme !== 'dark') theme = matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  document.documentElement.setAttribute('saved-theme', theme)
})()`

export async function siteStatsPage(
  request: Request,
  url: URL,
  env: SiteAnalyticsEnv,
): Promise<Response> {
  const nonce = crypto.randomUUID().replaceAll('-', '')
  const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex, nofollow">
<title>stats · aarnphm.xyz</title>
<script nonce="${nonce}">${THEME_SCRIPT}</script>
<link rel="stylesheet" href="${await stylesheetPath(env, url)}">
<style nonce="${nonce}">${SITE_STATS_CSS}</style>
<script type="module" src="/static/scripts/site-stats.js"></script>
</head>
<body data-slug="stats">
<main class="stats" id="stats"></main>
</body>
</html>`
  return new Response(request.method === 'HEAD' ? null : html, {
    headers: {
      'Cache-Control': 'no-store',
      'Content-Type': 'text/html; charset=utf-8',
      'Content-Security-Policy': `default-src 'none'; script-src 'self' 'nonce-${nonce}'; style-src 'self' 'nonce-${nonce}'; font-src 'self' data:; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`,
      'X-Robots-Tag': 'noindex, nofollow',
      'Referrer-Policy': 'no-referrer',
    },
  })
}
