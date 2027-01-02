const status = document.querySelector('#status')
const enable = document.querySelector('#enable')
const volume = document.querySelector('#volume')
const gain = document.querySelector('#gain')
const percent = document.querySelector('#percent')
const [tab] = await chrome.tabs.query({ active: true, currentWindow: true })
let site
let savedPercent = 100
try {
  site = new URL(tab?.url)
} catch {}

function display(value) {
  gain.valueAsNumber = value
  percent.value = `${gain.value}%`
  gain.setAttribute('aria-valuetext', percent.value)
}

function showSite(result, registered) {
  if (result.error) throw new Error(result.error)
  const rule = result.configuration.sites.find(item => item.id === site.hostname)
  if (!rule || !registered) {
    enable.hidden = false
    status.textContent = 'Enable Audio Output to adjust this site.'
    return
  }
  enable.hidden = true
  volume.hidden = false
  savedPercent = Math.round((rule.volume ?? 1) * 100)
  display(savedPercent)
  status.textContent = result.configuration.enabled
    ? rule.outputName
    : 'Open or resume Audio Output to apply changes.'
}

async function save(value) {
  display(value)
  try {
    const result = await chrome.runtime.sendMessage({
      type: 'set-volume',
      host: site.hostname,
      percent: value,
    })
    if (!result.superseded && gain.valueAsNumber === value) showSite(result, true)
  } catch (error) {
    if (gain.valueAsNumber !== value) return
    display(savedPercent)
    status.textContent = error.message
  }
}

gain.addEventListener('input', () => save(gain.valueAsNumber))
document.querySelector('#reset').addEventListener('click', () => save(100))

if (site?.protocol !== 'https:') {
  status.textContent = 'Open an HTTPS page to add a site.'
} else {
  document.querySelector('#site').textContent = site.hostname
  const id = `site-${site.hostname.replaceAll('.', '-')}`
  const pattern = `${site.origin}/*`
  const registered = async () =>
    site.hostname === 'music.youtube.com' ||
    (await chrome.scripting.getRegisteredContentScripts({ ids: [id] })).length > 0
  // An already-open tab may predate the current extension context.
  const attach = () =>
    chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] })

  try {
    const result = await chrome.runtime.sendMessage({ type: 'bridge-status' })
    const allowed =
      (await registered()) && (await chrome.permissions.contains({ origins: [pattern] }))
    if (allowed && result.configuration?.sites.some(rule => rule.id === site.hostname))
      await attach()
    showSite(result, allowed)
  } catch (error) {
    status.textContent = error.message
  }

  enable.addEventListener('click', async () => {
    try {
      if (!(await chrome.permissions.request({ origins: [pattern] }))) return
      if (!(await registered())) {
        await chrome.scripting.registerContentScripts([
          {
            id,
            matches: [pattern],
            js: ['content.js'],
            runAt: 'document_idle',
            persistAcrossSessions: true,
          },
        ])
      }
      const result = await chrome.runtime.sendMessage({ type: 'subscribe', host: site.hostname })
      if (result.error) throw new Error(result.error)
      await attach()
      showSite(result, true)
    } catch (error) {
      status.textContent = error.message
    }
  })
}
