import kernels from './models/kernels.mjs'
import { interiors } from './interiors.mjs'

const N = 160
// One RGBA strip per four channels. A full-screen triangle evaluates one layer.
const vertex = `#version 300 es
void main(){
  gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);
}`
const fragment = `#version 300 es
precision highp float;
uniform highp sampler2D source;
uniform highp sampler2D weights;
uniform int radius,groups;
uniform bool last;
out vec4 result;
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy);
  int row=p.y/160;
  p.y-=row*160;
  vec4 total=texelFetch(weights,ivec2(0,row),0);
  int column=1;
  for(int dy=-radius;dy<=radius;++dy){
    for(int dx=-radius;dx<=radius;++dx){
      ivec2 q=p+ivec2(dx,dy);
      if(q.x<0 || q.y<0 || q.x>=160 || q.y>=160){column+=groups*4;continue;}
      for(int g=0;g<groups;++g){
        vec4 x=texelFetch(source,q+ivec2(0,g*160),0);
        for(int c=0;c<4;++c){
          total+=x[c]*texelFetch(weights,ivec2(column,row),0);
          ++column;
        }
      }
    }
  }
  result=last?1./(1.+exp(-total)):max(total,vec4(0.));
}`

export function layout({ shape: [out, channels, k], scales, bias, q }) {
  const raw = new Int8Array(Uint8Array.from(atob(q), (c) => c.charCodeAt(0)).buffer)
  const groups = Math.ceil(channels / 4),
    height = Math.ceil(out / 4),
    width = 1 + k * k * groups * 4
  const values = new Float32Array(width * height * 4)
  for (let o = 0; o < out; o++) {
    const start = Math.floor(o / 4) * width * 4 + (o % 4)
    values[start] = bias[o]
    for (let j = 0; j < k * k; j++)
      for (let c = 0; c < channels; c++)
        values[start + 4 * (1 + j * groups * 4 + c)] =
          raw[(o * channels + c) * k * k + j] * scales[o]
  }
  return { width, height, values, groups, radius: k >> 1 }
}

export function gpu() {
  const gl = new OffscreenCanvas(N, N).getContext('webgl2', { antialias: false, depth: false })
  if (!gl?.getExtension('EXT_color_buffer_float'))
    throw Error('WebGL2 floating-point rendering unavailable')
  const program = gl.createProgram()
  for (const [kind, code] of [
    [gl.VERTEX_SHADER, vertex],
    [gl.FRAGMENT_SHADER, fragment],
  ]) {
    const shader = gl.createShader(kind)
    gl.shaderSource(shader, code)
    gl.compileShader(shader)
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader))
    gl.attachShader(program, shader)
    gl.deleteShader(shader)
  }
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
  gl.useProgram(program)
  const uniform = (name, n) => gl.uniform1i(gl.getUniformLocation(program, name), n)
  uniform('source', 0)
  uniform('weights', 1)
  const texture = (w, h, data = null, type = gl.FLOAT) => {
    const t = gl.createTexture()
    gl.bindTexture(gl.TEXTURE_2D, t)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST)
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST)
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      type === gl.FLOAT ? gl.RGBA32F : gl.RGBA8,
      w,
      h,
      0,
      gl.RGBA,
      type,
      data,
    )
    return t
  }
  const input = texture(N, N, null, gl.UNSIGNED_BYTE)
  const stages = kernels.map((layer) => {
    const { width, height, values, groups, radius } = layout(layer)
    const weights = texture(width, height, values),
      output = texture(N, N * height)
    const fb = gl.createFramebuffer()
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb)
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, output, 0)
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE)
      throw Error('Incomplete GPU target')
    return { fb, weights, output, height, groups, radius }
  })
  const read = new Float32Array(4 * N * N),
    masks = new Float32Array(2 * N * N)
  const ctx = new OffscreenCanvas(N, N).getContext('2d', { willReadFrequently: true })
  function infer(bytes) {
    gl.activeTexture(gl.TEXTURE0)
    gl.bindTexture(gl.TEXTURE_2D, input)
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, N, N, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
    for (const [i, stage] of stages.entries()) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, stage.fb)
      gl.viewport(0, 0, N, N * stage.height)
      gl.activeTexture(gl.TEXTURE1)
      gl.bindTexture(gl.TEXTURE_2D, stage.weights)
      gl.activeTexture(gl.TEXTURE0)
      gl.bindTexture(gl.TEXTURE_2D, i ? stages[i - 1].output : input)
      uniform('groups', stage.groups)
      uniform('radius', stage.radius)
      uniform('last', Number(i === stages.length - 1))
      gl.drawArrays(gl.TRIANGLES, 0, 3)
    }
    gl.readPixels(0, 0, N, N, gl.RGBA, gl.FLOAT, read)
    if (gl.isContextLost() || gl.getError() !== gl.NO_ERROR) throw Error('GPU inference failed')
    for (let i = 0; i < N * N; i++) {
      masks[i] = read[4 * i]
      masks[i + N * N] = read[4 * i + 1]
    }
    return masks
  }
  return {
    backend: 'WebGL2',
    infer,
    run(source) {
      ctx.drawImage(source, 0, 0, N, N)
      return interiors(infer(ctx.getImageData(0, 0, N, N).data), source.width, source.height)
    },
  }
}
