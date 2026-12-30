import { rootNavSignal } from './root-lifecycle'

type ReadingRag = typeof import('./reading-rag')

document.addEventListener('nav', () => {
  const article = document.querySelector<HTMLElement>(
    'body[data-layout="default"] .page-content.grid > article.main-col:not(.notebook-runtime-page)',
  )
  if (!article) return
  const paragraphs = [
    ...article.querySelectorAll<HTMLParagraphElement>(
      ':scope > p, .collapsible-header-content > p',
    ),
  ].filter(
    p =>
      !p.className &&
      !p.style.maxInlineSize &&
      p.textContent.length >= 80 &&
      !p.closest(
        'blockquote, aside, li, figure, table, details, .transclude, .footnotes, [contenteditable]',
      ) &&
      !p.querySelector('br, img, svg, button, .katex-display, .math-display, .sidenote'),
  )
  if (!paragraphs.length) return
  const signal = rootNavSignal(article)
  const source = new URL('reading-rag.js', import.meta.url).href
  const module: Promise<ReadingRag> = import(source)
  void Promise.all([module, document.fonts.ready])
    .then(([runtime]) => {
      if (!signal.aborted && article.isConnected)
        runtime.mountReadingRag(article, paragraphs, signal)
    })
    .catch(() => {
      // A missing optional chunk leaves the native paragraph layout intact.
    })
})
