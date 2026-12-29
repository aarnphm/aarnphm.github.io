/**
 * Layout of /stats. On a desktop the page is exactly one viewport: the chart takes the height the
 * lists leave, and a list shows at most ten rows, then scrolls inside its panel.
 */
export const SITE_STATS_CSS = `
.stats {
  --row: 1.6rem;
  --rule: 1px solid color-mix(in srgb, var(--gray) 55%, transparent);
  --views: #cdd597;
  --visitors: #fdb2a2;
  box-sizing: border-box;
  padding: 1rem 1.25rem;
  font: 400 var(--text-meta)/1.4 var(--codeFont);
  font-variant-numeric: tabular-nums;
  color: var(--darkgray);
}
.stats [hidden] { display: none; }
.stats-head { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; }
.stats-head h1 { flex: 1; margin: 0; font: 400 1.25rem/1.3 var(--headerFont); white-space: nowrap; }
.stats-host { inline-size: 14rem; }
.stats-period { inline-size: 11rem; }
.stats .g-select-trigger { inline-size: 100%; min-inline-size: 0; }
.stats-body { display: grid; gap: 1rem; min-height: 0; }
.stats-totals { display: flex; flex-wrap: wrap; gap: .25rem 2.5rem; margin: 0; }
.stats-totals div { display: flex; flex-direction: column-reverse; min-inline-size: 8rem; }
.stats-totals div:first-child { min-inline-size: 15rem; }
.stats-totals dt { margin: 0; font-weight: 400; }
.stats-totals dd { margin: 0; color: var(--dark); font-size: 1.7rem; line-height: 1.2; }
.stats-chart { display: grid; grid-template-rows: minmax(0, 1fr) auto; min-height: 0; line-height: 1.4; }
.stats-chart svg { display: block; width: 100%; height: 100%; min-height: 0; cursor: var(--cursor-pointer, pointer); }
.stats-chart svg:focus-visible { outline: 2px solid var(--dark); outline-offset: 2px; }
.stats-chart text { fill: var(--darkgray); font: 400 var(--text-meta)/1 var(--codeFont); }
.stats-chart rect.views { fill: var(--views); }
.stats-chart svg.picking rect.views:not(.picked) { opacity: .4; }
.stats-chart rect.hover { fill: color-mix(in srgb, var(--gray) 22%, transparent); }
.stats-chart path { fill: none; stroke: var(--visitors); stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.stats-chart line { stroke: color-mix(in srgb, var(--gray) 55%, transparent); }
.stats-chart line.level { stroke: color-mix(in srgb, var(--gray) 25%, transparent); }
.stats-chart figcaption { display: flex; flex-wrap: wrap; justify-content: flex-start; gap: 0 1.25rem; min-height: 1.4em; margin: 0; padding: 0 0 0 40px; font-size: inherit; text-align: start; }
.stats-chart .key::before { content: ""; display: inline-block; width: .7em; height: .7em; margin-inline-end: .45em; background: var(--views); }
.stats-chart .key.visitors::before { background: var(--visitors); }
.stats-panels { display: grid; gap: 1rem 1.75rem; min-height: 0; transition: opacity 120ms ease; }
.stats-panels[aria-busy="true"] { opacity: .45; }
.stats-panel { display: flex; flex-direction: column; min-width: 0; min-height: 0; }
.stats-scroll { overflow-y: auto; overscroll-behavior: contain; min-height: 0; max-height: calc(var(--row) * 11);
  scrollbar-width: thin; scrollbar-color: color-mix(in srgb, var(--gray) 45%, transparent) transparent; }
.stats-scroll:focus-visible, .stats a:focus-visible { outline: 2px solid var(--dark); outline-offset: -2px; }
.stats table { width: 100%; margin: 0; border: 0; border-collapse: separate; border-spacing: 0; table-layout: fixed; font: inherit; }
.stats :is(thead, tbody, tr) { border: 0; background: none; font: inherit; }
.stats :is(th, td) { box-sizing: border-box; height: var(--row); padding: 0 0 0 .5rem; border: 0; border-bottom: var(--rule); font: inherit;
  text-align: end; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.stats th { position: sticky; top: 0; z-index: 1; background: var(--light); color: var(--darkgray); }
.stats th:first-child { width: auto; padding-inline-start: 0; color: var(--dark); text-align: start; }
.stats th:nth-child(2) { width: 4.75rem; }
.stats th:nth-child(3) { width: 3.9rem; }
.stats td { color: var(--dark); }
.stats td:first-child { padding-inline-start: .25rem; text-align: start; color: var(--darkgray);
  background: linear-gradient(to right, color-mix(in srgb, var(--views) 38%, transparent) var(--share, 0%), transparent var(--share, 0%)); }
:root[saved-theme="dark"] .stats td:first-child {
  background: linear-gradient(to right, color-mix(in srgb, var(--views) 22%, transparent) var(--share, 0%), transparent var(--share, 0%)); }
.stats td a { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: inherit; font-weight: inherit; text-decoration: none; background: none; }
.stats-empty { margin: 0; line-height: var(--row); }
.stats-foot { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem .75rem; margin: 0; padding: 0; }
.stats-login { display: flex; flex-wrap: wrap; align-items: center; gap: .5rem; margin-top: 1.5rem; }
.stats-login input { box-sizing: border-box; inline-size: 16rem; min-height: 1.75rem; padding: .2rem .42rem; border: 1px solid var(--darkgray);
  border-radius: 0; background: var(--light); color: var(--dark); font: inherit; }
.stats-login input:focus-visible { outline: 2px solid var(--dark); outline-offset: -2px; }
@media (hover: hover) and (pointer: fine) {
  .stats td a:hover { color: var(--dark); text-decoration: underline; }
}
@media (pointer: coarse) {
  .stats { --control-height: 44px; }
  .stats-login input { min-height: 44px; }
}
.stats-chart { height: 14rem; }
.stats-panels { grid-template-columns: repeat(auto-fit, minmax(min(100%, 18rem), 1fr)); }
@media (min-width: 60rem) and (min-height: 38rem) {
  .stats { display: grid; grid-template-rows: auto minmax(0, 1fr); gap: 1rem; height: min(100dvh, 100vw); }
  .stats-body { grid-template-rows: auto minmax(6rem, 1fr) minmax(0, auto) auto; }
  .stats-chart { height: auto; }
  .stats-panels { grid-template-columns: repeat(20, minmax(0, 1fr)); grid-template-rows: minmax(0, auto) minmax(0, auto); }
  .stats-panel { grid-column: span 4; }
  .stats-panel:nth-child(-n + 4) { grid-column: span 5; }
}
`
