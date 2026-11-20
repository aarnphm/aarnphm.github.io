// The on-disk model contains a centre, three scales, colour/opacity and a quaternion.
// Project its three ellipsoid axes onto the camera plane to obtain the 2D covariance.
window.createGardenSplatOrbit = function (canvas, playback) {
  const gl = canvas.getContext('webgl2', { alpha: false, antialias: false })
  if (!gl) throw new Error('WebGL 2 unavailable')
  const vertex = `#version 300 es
    precision highp float;
    layout(location=0) in vec3 center;
    layout(location=1) in vec3 scales;
    layout(location=2) in vec4 rgba;
    layout(location=3) in vec4 rotation;
    uniform vec3 right, up, target;
    uniform vec2 size;
    uniform float zoom;
    out vec2 uv;
    out vec4 ink;
    vec3 rotate(vec3 p, vec4 q) {
      return p + 2.0 * cross(q.yzw, cross(q.yzw, p) + q.x * p);
    }
    void main() {
      vec4 q = normalize(rotation - 128.0);
      vec3 u = rotate(vec3(scales.x,0,0),q);
      vec3 v = rotate(vec3(0,scales.y,0),q);
      vec3 w = rotate(vec3(0,0,scales.z),q);
      vec3 colX = vec3(dot(right,u),dot(right,v),dot(right,w)) * zoom;
      vec3 colY = vec3(dot(up,u),dot(up,v),dot(up,w)) * zoom;
      float xx = dot(colX,colX) + .15;
      float xy = dot(colX,colY);
      float yy = dot(colY,colY) + .15;
      float a = sqrt(xx), b = xy/a, c = sqrt(max(.001, yy-b*b));
      uv = vec2((gl_VertexID & 1) == 0 ? -1. : 1., gl_VertexID < 2 ? -1. : 1.) * 1.60;
      vec2 delta = vec2(a * uv.x, b * uv.x + c * uv.y);
      vec2 origin = vec2(dot(center-target,right), dot(center-target,up)) * zoom;
      gl_Position = vec4(2.0 * (origin + delta) / size, 0, 1);
      ink = rgba;
    }`
  const fragment = `#version 300 es
    precision highp float;
    in vec2 uv;
    in vec4 ink;
    out vec4 pixel;
    void main() {
      float brush = clamp((exp(-.5 * dot(uv,uv)) - .28) / .46, 0., 1.);
      if (brush == 0.) discard;
      pixel = vec4(ink.rgb, ink.a * brush);
    }`
  const program = gl.createProgram()
  for (const [kind, source] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment],
  ]) {
    const shader = gl.createShader(kind)
    gl.shaderSource(shader, source)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program, shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS))
    throw new Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer())
  for (const [index, width, type, normalized, offset] of [
    [0, 3, gl.FLOAT, false, 0],
    [1, 3, gl.FLOAT, false, 12],
    [2, 4, gl.UNSIGNED_BYTE, true, 24],
    [3, 4, gl.UNSIGNED_BYTE, false, 28],
  ]) {
    gl.enableVertexAttribArray(index)
    gl.vertexAttribPointer(index, width, type, normalized, 32, offset)
    gl.vertexAttribDivisor(index, 1)
  }
  gl.enable(gl.BLEND)
  gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA)
  const loc = Object.fromEntries(
    ['right', 'up', 'zoom', 'size', 'target'].map(k => [k, gl.getUniformLocation(program, k)]),
  )
  let model, camera, yaw, pitch, order, sorted, depths, frame
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const listeners = new AbortController()
  let play = !reduced.matches,
    visible = false,
    tracking = true,
    elapsed = 0,
    driftStart = 0,
    previous = null
  const interval = 1000 / 24
  function active() {
    return play && visible && !document.hidden && !canvas.hidden
  }
  function drift() {
    return tracking ? 10 * Math.sin(((elapsed - driftStart) * Math.PI) / 13) : 0
  }
  function draw(now) {
    frame = 0
    if (!model || document.hidden || !visible || canvas.hidden) {
      previous = null
      return
    }
    if (active()) {
      if (previous !== null && now - previous < interval - 1) {
        redraw()
        return
      }
      if (previous !== null) elapsed += Math.min((now - previous) / 1000, 0.15)
      previous = now
    }
    const a = ((yaw + drift()) * Math.PI) / 180,
      b = (pitch * Math.PI) / 180
    model.pose(elapsed, a)
    const right = [Math.cos(a), 0, -Math.sin(a)]
    const up = [-Math.sin(a) * Math.sin(b), Math.cos(b), -Math.cos(a) * Math.sin(b)]
    const eye = [Math.sin(a) * Math.cos(b), Math.sin(b), Math.cos(a) * Math.cos(b)]
    for (let i = 0; i < depths.length; i++) {
      const p = i * 8
      depths[i] =
        model.floats[p] * eye[0] + model.floats[p + 1] * eye[1] + model.floats[p + 2] * eye[2]
    }
    order.sort((x, y) => depths[x] - depths[y] || x - y)
    for (let i = 0; i < order.length; i++) {
      const p = order[i] * 8
      for (let j = 0; j < 8; j++) sorted[i * 8 + j] = model.words[p + j]
    }
    gl.bufferData(gl.ARRAY_BUFFER, sorted, gl.DYNAMIC_DRAW)
    // One consistent pixel pitch keeps the plate grain when the frame is enlarged.
    const width = Math.max(240, Math.min(480, Math.round(canvas.clientWidth)))
    const height = Math.round(width * 0.75)
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    gl.viewport(0, 0, width, height)
    gl.clearColor(1, 252 / 255, 240 / 255, 1)
    gl.clear(gl.COLOR_BUFFER_BIT)
    gl.uniform3fv(loc.right, right)
    gl.uniform3fv(loc.up, up)
    gl.uniform3fv(loc.target, camera.target)
    gl.uniform1f(loc.zoom, height / camera.span)
    gl.uniform2f(loc.size, width, height)
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, order.length)
    if (active()) redraw()
  }
  function redraw() {
    if (!frame) frame = requestAnimationFrame(draw)
  }
  function reset() {
    driftStart = elapsed
    tracking = true
    yaw = camera.yaw
    pitch = camera.pitch
    redraw()
  }
  function refresh() {
    previous = null
    if (frame) cancelAnimationFrame(frame)
    frame = 0
    playback.textContent = play ? 'pause' : 'play'
    playback.setAttribute('aria-label', play ? 'pause animation' : 'play animation')
    redraw()
  }
  const resize = new ResizeObserver(redraw)
  resize.observe(canvas)
  const visibility = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    refresh()
  })
  visibility.observe(canvas)
  const options = { signal: listeners.signal }
  playback.addEventListener(
    'click',
    () => {
      play = !play
      refresh()
    },
    options,
  )
  reduced.addEventListener(
    'change',
    () => {
      play = !reduced.matches
      refresh()
    },
    options,
  )
  document.addEventListener('visibilitychange', refresh, options)
  return {
    show(bytes, rig, pose) {
      if (!bytes.byteLength || bytes.byteLength % 32) throw new Error('Invalid splat model')
      model = window.createGardenSplatMotion(bytes, rig)
      elapsed = 0
      previous = null
      const count = bytes.byteLength / 32
      order = Uint32Array.from({ length: count }, (_, i) => i)
      sorted = new Uint32Array(count * 8)
      depths = new Float32Array(count)
      camera = pose
      reset()
      refresh()
    },
    turn(dx, dy) {
      yaw += drift() + dx
      tracking = false
      pitch = Math.max(2, Math.min(75, pitch + dy))
      redraw()
    },
    reset,
    dispose() {
      listeners.abort()
      visibility.disconnect()
      resize.disconnect()
      if (frame) cancelAnimationFrame(frame)
    },
  }
}
