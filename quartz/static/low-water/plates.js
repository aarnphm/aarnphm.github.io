;(() => {
  const entries = {
    'half-gate': [
      'the half gate',
      'Half the flow turns the millwheel. The keeper walks the stone span at dawn to lift the two gates.',
      'A salmon-roofed mill, a timber wheel and a twin-arched stone sluice.',
    ],
    'third-house': [
      'the third house',
      'A third feeds the nursery. When the river drops below the lowest step, the growers carry the seedlings down to the water.',
      'A barrel-vaulted glasshouse with three linen shades, three outdoor beds and a forked sage pennant.',
    ],
    'sixth-light': [
      'the sixth light',
      'The last sixth keeps the boat channel wet. At dusk the keeper lights the lantern for the growers coming home.',
      'A striped estuary light above a skiff tied to a timber jetty. Three terns turn over the channel.',
    ],
  }
  const embedded = JSON.parse(document.querySelector('#edition')?.textContent || '{}')
  const asset = name => embedded[name] || name
  const canvas = document.querySelector('canvas')
  const still = document.querySelector('#still')
  const film = document.querySelector('video')
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  reduced.addEventListener('change', () => {
    if (reduced.matches) film.pause()
  })
  const hint = document.querySelector('#hint')
  const instrument = document.querySelector('.instrument')
  const download = document.querySelector('#download')
  const links = [...document.querySelectorAll('nav a')]
  const cameras = fetch(asset('cameras.json')).then(response => {
    if (!response.ok) throw new Error('Camera file unavailable')
    return response.json()
  })
  const cache = new Map()
  let orbit,
    sequence = 0,
    drag = null
  let currentId = 'half-gate'
  function recordedView() {
    canvas.hidden = true
    instrument.hidden = true
    film.setAttribute('aria-label', 'Recorded animation of ' + entries[currentId][0])
    film.poster = asset(currentId + '.webp')
    film.src = asset(currentId + '.mp4')
    film.hidden = false
    hint.textContent = 'recorded view'
    if (!reduced.matches && !document.hidden) film.play().catch(() => {})
  }
  film.addEventListener('error', () => {
    if (film.hidden) return
    film.hidden = true
    hint.textContent = 'still view'
  })
  async function select() {
    const request = ++sequence
    const key = location.hash.slice(1)
    const id = Object.hasOwn(entries, key) ? key : 'half-gate'
    currentId = id
    film.pause()
    film.hidden = true
    const [title, story, description] = entries[id]
    for (const link of links) {
      if (link.hash === '#' + id) link.setAttribute('aria-current', 'location')
      else link.removeAttribute('aria-current')
    }
    document.querySelector('#name').textContent = title
    document.querySelector('#caption').textContent = story
    download.href = asset(id + '.splat')
    download.download = id + '.splat'
    still.src = asset(id + '.webp')
    still.alt = description
    canvas.hidden = true
    instrument.hidden = true
    hint.textContent = ''
    canvas.setAttribute(
      'aria-label',
      description + ' Drag or use the arrow keys to orbit. Home restores the first view.',
    )
    try {
      if (!cache.has(id)) {
        cache.set(
          id,
          Promise.all([
            fetch(asset(id + '.splat')).then(response => {
              if (!response.ok) throw new Error('Model unavailable')
              return response.arrayBuffer()
            }),
            fetch(asset(id + '.motion.json')).then(response => {
              if (!response.ok) throw new Error('Motion unavailable')
              return response.json()
            }),
          ]).catch(error => {
            cache.delete(id)
            throw error
          }),
        )
      }
      const [[model, rig], poses] = await Promise.all([cache.get(id), cameras])
      if (request !== sequence) return
      orbit ??= window.createGardenSplatOrbit(canvas, document.querySelector('#playback'))
      canvas.hidden = false
      orbit.show(model, rig, poses[id])
      instrument.hidden = false
      hint.textContent = 'drag or use arrow keys'
    } catch {
      if (request !== sequence) return
      recordedView()
    }
  }
  document.querySelector('#left').addEventListener('click', () => orbit.turn(-15, 0))
  document.querySelector('#right').addEventListener('click', () => orbit.turn(15, 0))
  document.querySelector('#reset').addEventListener('click', () => orbit.reset())
  canvas.addEventListener('keydown', e => {
    const steps = { ArrowLeft: [-10, 0], ArrowRight: [10, 0], ArrowUp: [0, 6], ArrowDown: [0, -6] }
    if (e.key === 'Home') orbit.reset()
    else if (Object.hasOwn(steps, e.key)) orbit.turn(...steps[e.key])
    else return
    e.preventDefault()
  })
  canvas.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button !== 0) return
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY }
    canvas.setPointerCapture(e.pointerId)
  })
  canvas.addEventListener('pointermove', e => {
    if (e.pointerId !== drag?.id) return
    orbit.turn((drag.x - e.clientX) * 0.42, (e.clientY - drag.y) * 0.22)
    drag.x = e.clientX
    drag.y = e.clientY
  })
  canvas.addEventListener('lostpointercapture', () => {
    drag = null
  })
  canvas.addEventListener('webglcontextlost', event => {
    event.preventDefault()
    orbit?.dispose()
    orbit = undefined
    recordedView()
  })
  canvas.addEventListener('webglcontextrestored', select)
  window.addEventListener('hashchange', select)
  select()
})()
