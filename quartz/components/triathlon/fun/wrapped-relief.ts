const turn = 2 * Math.PI

/** A card in the print: its bitmap, and where the pointer's lamp falls in card widths. */
export interface ReliefCard {
  bitmap: ImageBitmap
  lamp: [x: number, y: number]
}

export interface Lamp {
  x: number
  y: number
  over: boolean
  glow: number
}

export const plateWidth = 624
export const plateHeight = 416
const slots = 3

const vertex = `
attribute vec2 a;
varying vec2 p;
void main() {
  p = a;
  gl_Position = vec4(a.x * 2. - 1., 1. - a.y * 2., 0., 1.);
}`

// The WebP is already lit from the upper left. Its own brightness stands in for the height of
// the paint, so a new light only has to be divided by the one that was baked.
const fragment = `
precision highp float;
varying vec2 p;
uniform sampler2D card;
uniform vec3 sweep;
uniform vec3 lamp;
const vec2 texel = vec2(1. / 624., 1. / 832.);
const vec3 baked = vec3(-.3747, -.3747, .848);
float rise(vec2 uv) {
  return dot(texture2D(card, uv).rgb, vec3(.3, .5, .2));
}
float body(vec3 n, vec3 l) {
  return .3 + .7 * max(dot(n, l), 0.) / l.z;
}
float gloss(vec3 n, vec3 l) {
  return pow(max(dot(n, normalize(l + vec3(0., 0., 1.))), 0.), 40.) - pow(normalize(l + vec3(0., 0., 1.)).z, 40.);
}
void main() {
  vec2 uv = vec2(p.x, .5 + p.y * .5);
  vec3 color = texture2D(card, uv).rgb;
  vec2 dx = vec2(texel.x, 0.);
  vec2 dy = vec2(0., texel.y);
  vec2 slope = vec2(rise(uv + dx) - rise(uv - dx), rise(uv + dy) - rise(uv - dy));
  slope += .5 * vec2(rise(uv + 2. * dx) - rise(uv - 2. * dx), rise(uv + 2. * dy) - rise(uv - 2. * dy));
  vec3 n = normalize(vec3(-1.1 * slope, 1.));
  vec3 near = normalize(vec3(lamp.xy - vec2(p.x, p.y * .6667 + .6667), .62));
  vec3 l = normalize(mix(sweep, near, lamp.z));
  float shade = clamp(body(n, l) / body(n, baked), .72, 1.3);
  vec3 lit = color * shade + vec3(1., .95, .84) * .3 * (gloss(n, l) - gloss(n, baked));
  gl_FragColor = vec4(mix(color, lit, smoothstep(.09, .2, p.y)), 1.);
}`

function setup() {
  const canvas = document.createElement('canvas')
  canvas.width = plateWidth * slots
  canvas.height = plateHeight
  // A software renderer triples the slide's work, and some browsers don't own up to one.
  const gl = canvas.getContext('webgl', {
    alpha: false,
    antialias: false,
    depth: false,
    failIfMajorPerformanceCaveat: true,
  })
  const program = gl?.createProgram()
  if (!gl || !program) return null
  const info = gl.getExtension('WEBGL_debug_renderer_info')
  const renderer = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER))
  if (/swiftshader|llvmpipe|software|basic render/i.test(renderer)) return null
  const parallel = gl.getExtension('KHR_parallel_shader_compile')
  for (const [type, source] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment],
  ] as const) {
    const shader = gl.createShader(type)
    if (!shader) return null
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    gl.attachShader(program, shader)
  }
  gl.bindAttribLocation(program, 0, 'a')
  gl.linkProgram(program)

  let uniforms:
    | { sweep: WebGLUniformLocation | null; lamp: WebGLUniformLocation | null }
    | undefined
  let broken = false
  // Asking for the link result blocks until the driver has it, so ask whether it is done first.
  const compiled = () => {
    if (uniforms || broken) return uniforms
    if (parallel && !gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR)) return
    broken = !gl.getProgramParameter(program, gl.LINK_STATUS)
    if (broken) return
    gl.useProgram(program)
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW)
    gl.enableVertexAttribArray(0)
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
    uniforms = {
      sweep: gl.getUniformLocation(program, 'sweep'),
      lamp: gl.getUniformLocation(program, 'lamp'),
    }
    return uniforms
  }

  const textures = new WeakMap<ImageBitmap, WebGLTexture>()
  const upload = (bitmap: ImageBitmap) => {
    const texture = gl.createTexture()
    if (!texture) return
    textures.set(bitmap, texture)
    gl.bindTexture(gl.TEXTURE_2D, texture)
    // The sides aren't powers of two, which WebGL 1 only samples clamped and without mipmaps.
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, bitmap)
  }
  return { canvas, gl, compiled, textures, upload }
}

let engine: ReturnType<typeof setup> | undefined
// Eases the new light in from the baked one, since the engine is ready some frames late.
let warmth = 0

/**
 * Relights the painted halves side by side on one strip. Null means the baked light already
 * fits, or WebGL is missing or still warming up; either way the plain cards stand.
 */
export function relight(cards: ReliefCard[], phase: number, glow: number) {
  // The light starts and ends each loop where it was baked, so a still print needs no GPU.
  const swing = Math.sin(phase * turn)
  if (!cards.length || (Math.abs(swing) < 1e-3 && glow < 1e-3)) return null
  if (engine === undefined || engine?.gl.isContextLost()) {
    warmth = 0
    engine = setup()
    return null
  }
  if (!engine) return null
  const { canvas, gl, compiled, textures, upload } = engine
  const uniforms = compiled()
  if (!uniforms) return null
  // One upload per frame.
  const cold = cards.find(card => !textures.has(card.bitmap))
  if (cold) {
    upload(cold.bitmap)
    return null
  }
  warmth = Math.min(1, warmth + 0.05)
  const angle = (225 / 360) * turn + 1.15 * swing * warmth
  gl.uniform3f(uniforms.sweep, Math.cos(angle) * 0.53, Math.sin(angle) * 0.53, 0.848)
  for (const [i, card] of cards.entries()) {
    gl.bindTexture(gl.TEXTURE_2D, textures.get(card.bitmap) ?? null)
    gl.viewport(i * plateWidth, 0, plateWidth, plateHeight)
    gl.uniform3f(uniforms.lamp, card.lamp[0], card.lamp[1], glow * warmth)
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
  }
  return canvas
}

const lamps = new WeakMap<HTMLCanvasElement, Lamp>()

/** The mouse over a poster, in poster pixels. One listener per canvas, dropped with it. */
export function lampOver(canvas: HTMLCanvasElement): Lamp {
  const known = lamps.get(canvas)
  if (known) return known
  const lamp: Lamp = { x: 0, y: 0, over: false, glow: 0 }
  canvas.addEventListener('pointermove', event => {
    if (event.pointerType === 'touch') return
    lamp.x = (event.offsetX / canvas.clientWidth) * canvas.width
    lamp.y = (event.offsetY / canvas.clientHeight) * canvas.height
    lamp.over = true
  })
  canvas.addEventListener('pointerleave', () => {
    lamp.over = false
  })
  lamps.set(canvas, lamp)
  return lamp
}
