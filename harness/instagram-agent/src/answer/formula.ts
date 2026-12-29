import katex from 'katex'
import type { Part } from '../instagram/outbox'
import { readBody } from '../http'
import { string, text, type Tool, ToolError } from '../tool'
import { MAX_PART } from './message'

const MAX_DRAWN = 5
const SCALE = 3
const MAX_WIDTH = 760
const MAX_BYTES = 1_500_000
const KATEX = `https://cdn.jsdelivr.net/npm/katex@${katex.version}/dist/`

/** Draws LaTeX as a picture, since Instagram shows it as code. The last one drawn is `picture[0]`. */
export function formulaTool(browser: BrowserRun, picture: Part[]): Tool {
  let drawn = 0
  return {
    name: 'show_formula',
    description:
      'Draws one formula as a picture that is sent right after your message. Use it when plain characters cannot show the formula clearly.',
    properties: {
      latex: string(
        'The formula in LaTeX for KaTeX, without dollar signs. Put several lines in one aligned block.',
      ),
      plain: string(
        'The same formula in plain characters such as x², √ and ≤. It is sent if the picture cannot be.',
      ),
    },
    required: ['latex', 'plain'],
    async run(args) {
      const [latex, plain] = [text(args.latex), text(args.plain)]
      if (!latex || !plain) throw new ToolError('latex and plain are both needed')
      if (++drawn > MAX_DRAWN) throw new ToolError('no more tries, so write it as plain text')
      const image = await drawFormula(browser, latex)
      picture[0] = { text: plain.slice(0, MAX_PART), image }
      return 'Done. The picture will follow your message. Only the last one you draw is sent.'
    },
  }
}

async function drawFormula(browser: BrowserRun, latex: string) {
  const html = page(toHtml(latex))
  const response = await browser
    .quickAction('screenshot', {
      html,
      selector: '#formula',
      viewport: { width: 1600, height: 900, deviceScaleFactor: SCALE },
      gotoOptions: { waitUntil: 'networkidle0', timeout: 15_000 },
      actionTimeout: 10_000,
    })
    .catch(error => console.warn('browser failed:', String(error)))
  if (!response?.ok || !response.headers.get('content-type')?.startsWith('image/png')) {
    console.warn('formula not drawn:', response?.status, (await response?.text())?.slice(0, 300))
    throw new ToolError('the picture could not be drawn, so write the formula as plain text')
  }
  const png = new Uint8Array(await (await readBody(response, MAX_BYTES)).arrayBuffer())
  // The width is in the file's header.
  if (new DataView(png.buffer).getUint32(16) > MAX_WIDTH * SCALE) {
    throw new ToolError('it is too wide for a phone, so break it over lines with aligned')
  }
  return png
}

function toHtml(latex: string) {
  try {
    return katex.renderToString(latex, {
      displayMode: true,
      output: 'html',
      strict: 'ignore',
      maxExpand: 200,
      maxSize: 10,
      // Links, pictures and raw HTML. Without this KaTeX prints their names in red instead.
      trust: ({ command }) => {
        throw new Error(`${command} is not allowed`)
      },
    })
  } catch (error) {
    throw new ToolError(error instanceof Error ? error.message.slice(0, 300) : 'bad LaTeX')
  }
}

/** Loads nothing but KaTeX's own styles and fonts, and runs no scripts. */
function page(formula: string) {
  return `<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline' ${KATEX}; font-src ${KATEX}">
<link rel="stylesheet" href="${KATEX}katex.min.css">
<style>
body { margin: 0; background: rgb(255, 252, 240); }
#formula { display: inline-block; min-width: 304px; padding: 28px; font-size: 24px; background: rgb(255, 252, 240); color: rgb(16, 15, 15); }
.katex-display { margin: 0; }
</style></head><body><div id="formula">${formula}</div></body></html>`
}
