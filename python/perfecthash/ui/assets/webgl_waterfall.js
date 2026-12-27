// Copyright (c) 2026 Trent Nelson
// SPDX-License-Identifier: Apache-2.0

// A texture column holds the row counts, then the mean, standard deviation
// and phase boundary flag. The last three texels never occupy screen space.
export const palettes = {
  Turbo: "332467 404eb9 4781fa 2db3ee 1adbc8 46f884 94fe46 cde934 f9b32d f4711c d73506 900d00",
  Inferno: "110c29 290b54 4a0c6b 6a176e 932667 bc3754 dd513a f37819 fca50a f6d746 fcffa4",
  Viridis: "440154 482475 414487 355f8d 2a788e 21918c 22a884 44bf70 7ad151 bddf26 fde725",
  Plasma: "0d0887 41049d 6a00a8 8f0da4 b12a90 cc4778 e16462 f2844b fca636 fcce25 f0f921",
};
const rgba = hex => [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16)).concat(255);

function colorTable(name) {
  const stops = palettes[name].split(" ").map(rgba);
  const table = new Uint8Array(256 * 4);
  table.set(rgba("09111e"));
  for (let i = 1; i < 256; i++) {
    const offset = (i - 1) / 254 * (stops.length - 1);
    const j = Math.min(Math.floor(offset), stops.length - 2);
    table.set(stops[j].map((n, c) => Math.round(n + (offset - j) * (stops[j + 1][c] - n))), i * 4);
  }
  return table;
}

const vertex = `#version 300 es
void main() {
    vec2 corner = vec2(gl_VertexID == 1 ? 2.0 : 0.0, gl_VertexID == 2 ? 2.0 : 0.0);
    gl_Position = vec4(2.0 * corner - 1.0, 0., 1.);
}`;

const fragment = `#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D ring;
uniform sampler2D lut;
uniform vec2 resolution, cursor;
uniform int start, lengthX, validX;
uniform float exposure, sigma, maximum;
uniform bool logarithmic, encoded;
out vec4 color;

float readValue(int x, int y) {
    vec4 texel = texelFetch(ring, ivec2(x, y), 0);
    if (!encoded) return texel.r;
    uvec4 bytes = uvec4(round(texel * 255.0));
    return uintBitsToFloat(bytes.r | bytes.g << 8 | bytes.b << 16 | bytes.a << 24);
}

void main() {
    ivec2 size = textureSize(ring, 0);
    int rows = size.y - 3;
    vec2 position = vec2(gl_FragCoord.x, resolution.y - gl_FragCoord.y);
    float column = position.x * float(lengthX) / resolution.x;
    int x = (start + int(column)) % size.x;
    int y = int(position.y * float(rows) / resolution.y);
    float count = readValue(x, y);
    bool visible = int(column) < validX;
    int index = 0;
    if (visible && count > 0.0 &&
        (sigma == 0.0 || count >= readValue(x, rows) + sigma * readValue(x, rows + 1))) {
        float t = logarithmic ? log(1.0 + count) / log(1.0 + maximum) : count / maximum;
        index = 1 + int(clamp(t * exposure, 0.0, 1.0) * 254.0);
    }
    color = texelFetch(lut, ivec2(index, 0), 0);
    if (visible && fract(column) * resolution.x < float(lengthX) &&
        readValue(x, rows + 2) > 0.0) color.rgb = mix(color.rgb, vec3(1.0, 0.79, 0.38), 0.66);
    vec2 d = abs(floor(position) - floor(cursor));
    if (min(d.x, d.y) < 1.0) color.rgb = mix(color.rgb, vec3(1.0), 0.75);
}`;

function createProgram(gl) {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  return program;
}

export const CAPACITY = 2048; // guaranteed MAX_TEXTURE_SIZE minimum for WebGL2

export class Waterfall {
  constructor(canvas, rows, invalidate) {
    this.canvas = canvas;
    this.rows = rows;
    this.stride = rows + 3;
    this.data = new Float32Array(CAPACITY * this.stride);
    this.gl = canvas.getContext("webgl2", {
      antialias: false, alpha: false, depth: false, preserveDrawingBuffer: true,
    });
    if (this.gl) {
      this.initialize();
      canvas.addEventListener("webglcontextlost", e => e.preventDefault());
      canvas.addEventListener("webglcontextrestored", () => {
        this.initialize();
        invalidate();
      });
    } else {
      this.ctx = canvas.getContext("2d");
    }
    canvas.dataset.renderer = this.gl ? "WebGL2" : "Canvas2D";
  }

  initialize() {
    const gl = this.gl;
    this.palette = null;
    const program = createProgram(gl);
    this.uniforms = {};
    for (const name of ["lut", "encoded", "resolution", "cursor", "start", "lengthX", "validX", "logarithmic", "maximum", "exposure", "sigma"]) {
      this.uniforms[name] = gl.getUniformLocation(program, name);
    }
    this.encoded = !(gl.getExtension("EXT_color_buffer_float") && gl.getExtension("OES_texture_float_linear"));
    this.canvas.dataset.storage = this.encoded ? "RGBA8" : "R32F";
    for (const unit of [1, 0]) {
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    }
    gl.uniform1i(this.uniforms.lut, 1);
    gl.uniform1i(this.uniforms.encoded, this.encoded);
    gl.texStorage2D(gl.TEXTURE_2D, 1, this.encoded ? gl.RGBA8 : gl.R32F, CAPACITY, this.stride);
    for (let i = 0; i < CAPACITY; i++) {
      if (this.data[i * this.stride + this.rows] > 0) this.upload(i);
    }
  }

  upload(slot) {
    const gl = this.gl, start = slot * this.stride;
    if (this.encoded) {
      const bytes = new Uint8Array(this.data.buffer, start * 4, this.stride * 4);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, slot, 0, 1, this.stride, gl.RGBA, gl.UNSIGNED_BYTE, bytes);
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, slot, 0, 1, this.stride, gl.RED, gl.FLOAT, this.data, start);
    }
  }

  put(index, counts, phase) {
    const slot = index % CAPACITY, offset = slot * this.stride;
    let sum = 0, squares = 0;
    for (const value of counts) {
      sum += value;
      squares += value * value;
    }
    const mean = sum / this.rows;
    this.data.set(counts, offset);
    this.data.set([mean, Math.sqrt(Math.max(0, squares / this.rows - mean * mean)), +phase], offset + this.rows);
    if (this.gl) this.upload(slot);
  }

  draw(frame) {
    const {canvas, gl} = this;
    if (this.palette !== frame.palette) {
      this.palette = frame.palette;
      this.table = colorTable(this.palette);
      if (gl) {
        gl.activeTexture(gl.TEXTURE1);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 256, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, this.table);
        gl.activeTexture(gl.TEXTURE0);
      }
    }
    if (!gl) return this.drawSoftware(frame);
    if (gl.isContextLost()) return;

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(this.uniforms.resolution, canvas.width, canvas.height);
    gl.uniform2f(this.uniforms.cursor, frame.x, frame.y);
    gl.uniform1i(this.uniforms.start, frame.start % CAPACITY);
    gl.uniform1i(this.uniforms.lengthX, frame.length);
    gl.uniform1i(this.uniforms.validX, frame.valid);
    gl.uniform1i(this.uniforms.logarithmic, frame.log);
    gl.uniform1f(this.uniforms.maximum, frame.maximum);
    gl.uniform1f(this.uniforms.exposure, frame.exposure);
    gl.uniform1f(this.uniforms.sigma, frame.sigma);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  drawSoftware({start, length, valid, log, maximum, exposure, sigma, x, y}) {
    const {ctx, data, rows, stride, canvas: {width, height}} = this;
    const image = ctx.createImageData(length, rows);
    const pixels = new Uint32Array(image.data.buffer), colors = new Uint32Array(this.table.buffer);
    const scale = exposure / (log ? Math.log1p(maximum) : maximum);
    for (let i = 0; i < length; i++) {
      const offset = ((i + start) % CAPACITY) * stride;
      const threshold = sigma ? data[offset + rows] + sigma * data[offset + rows + 1] : 0;
      for (let j = 0; j < rows; j++) {
        const count = data[offset + j];
        const t = (log ? Math.log1p(count) : count) * scale;
        pixels[j * length + i] = colors[i < valid && count && count >= threshold ? 1 + Math.floor(254 * Math.min(1, t)) : 0];
      }
    }
    this.small ??= document.createElement("canvas");
    this.small.width = length;
    this.small.height = rows;
    this.small.getContext("2d").putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.small, 0, 0, width, height);
    ctx.fillStyle = "#ffca60aa";
    for (let i = 0; i < valid; i++) {
      if (data[((i + start) % CAPACITY) * stride + rows + 2]) ctx.fillRect(Math.floor(i * width / length), 0, 1, height);
    }
    ctx.fillStyle = "#ffffffbf";
    ctx.fillRect(Math.floor(x), 0, 1, height);
    ctx.fillRect(0, Math.floor(y), width, 1);
  }
}
