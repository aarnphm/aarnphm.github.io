const hostName = 'xyz.aarnphm.audiooutput'
const clients = new Set()
const volumeChanges = new Map()
let nativePort
let bridgeTimer
let configuration = { enabled: false, sites: [] }
let bridgeError = 'Connecting to Audio Output'

function broadcast(host) {
  for (const client of clients) {
    if (host && client.host !== host) continue
    const rule = configuration.sites.find(site => site.id === client.host)
    const change = volumeChanges.get(client.host)
    client.port.postMessage({
      type: 'configuration',
      enabled: configuration.enabled,
      rule: rule && change ? { ...rule, volume: change.percent / 100 } : rule,
      error: bridgeError,
    })
  }
}

function disconnect() {
  clearTimeout(bridgeTimer)
  const port = nativePort
  nativePort = undefined
  port?.disconnect()
  configuration.enabled = false
}

function connect() {
  if (nativePort || !clients.size) return
  clearTimeout(bridgeTimer)
  const port = chrome.runtime.connectNative(hostName)
  nativePort = port
  const snapshot = () => port.postMessage({ type: 'snapshot' })
  port.onMessage.addListener(message => {
    if (port !== nativePort) return
    if (message.configuration) {
      configuration = message.configuration
      bridgeError = ''
      if (configuration.enabled) {
        bridgeTimer = setTimeout(snapshot, 2000)
      } else {
        // Keep an open player resumable without keeping a disabled host alive.
        disconnect()
        bridgeTimer = setTimeout(connect, 10000)
      }
      broadcast()
    } else if (message.error) {
      bridgeError = message.error
    }
  })
  port.onDisconnect.addListener(() => {
    if (port !== nativePort) return
    bridgeError = chrome.runtime.lastError?.message ?? 'Desktop bridge disconnected'
    disconnect()
    broadcast()
    bridgeTimer = setTimeout(connect, 3000)
  })
  snapshot()
}

chrome.runtime.onConnect.addListener(port => {
  if (port.name !== 'audiooutput-site' || !port.sender?.url) return
  const url = new URL(port.sender.url)
  if (url.protocol !== 'https:') return
  const client = { port, host: url.hostname }
  clients.add(client)
  port.onDisconnect.addListener(() => {
    clients.delete(client)
    if (!clients.size) disconnect()
  })
  port.onMessage.addListener(message => {
    if (
      message.type === 'status' &&
      configuration.enabled &&
      configuration.sites.some(site => site.id === client.host)
    ) {
      nativePort?.postMessage({
        type: 'status',
        host: client.host,
        state: message.state,
        detail: String(message.detail).slice(0, 500),
        outputUID: message.outputUID,
      })
    }
  })
  connect()
  broadcast()
})

function popupRequest(request) {
  return chrome.runtime.sendNativeMessage(hostName, request).then(
    response => ({ ...response, connected: Boolean(response.configuration) }),
    error => ({ error: error.message, connected: false }),
  )
}

// Preview every step, but launch a one-shot host only when the slider settles.
// Own the timer here so closing the popup doesn't lose the last step.
let writes = Promise.resolve()
function setVolume(host, percent, reply) {
  const previous = volumeChanges.get(host)
  if (previous) {
    clearTimeout(previous.timer)
    previous.reply({ superseded: true })
  }
  const change = { percent, reply }
  volumeChanges.set(host, change)
  broadcast(host)
  change.timer = setTimeout(() => {
    writes = writes.then(async () => {
      if (volumeChanges.get(host) !== change) return
      const result = await popupRequest({ type: 'set-volume', host, percent })
      const rule = configuration.sites.find(site => site.id === host)
      if (rule && result.connected) rule.volume = percent / 100
      if (volumeChanges.get(host) !== change) return
      volumeChanges.delete(host)
      broadcast(host)
      reply(result)
    })
  }, 150)
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.id !== chrome.runtime.id) return
  if (message.type === 'bridge-status') {
    void popupRequest({ type: 'snapshot' }).then(reply)
  } else if (message.type === 'subscribe' && !sender.tab) {
    void popupRequest({ type: 'subscribe', host: message.host }).then(reply)
  } else if (message.type === 'set-volume' && !sender.tab) {
    const { host, percent } = message
    if (
      typeof host !== 'string' ||
      !Number.isInteger(percent) ||
      percent < 0 ||
      percent > 300 ||
      percent % 5
    ) {
      reply({ error: 'Invalid site volume' })
      return
    }
    setVolume(host, percent, reply)
  } else return
  return true
})

chrome.runtime.onInstalled.addListener(async () => {
  const tabs = await chrome.tabs.query({ url: 'https://music.youtube.com/*' })
  for (const tab of tabs) {
    if (tab.id === undefined) continue
    try {
      await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] })
    } catch (error) {
      console.error('Audio Output could not attach to the open player:', error.message)
    }
  }
})
