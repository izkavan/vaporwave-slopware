/* Phase 3C: Real-time 60fps WebGL2 Lens Emulation, Correction & Creative Optics Engine */

const VERT_SRC = `#version 300 es
in vec2 a_pos;
out vec2 v_uv;
void main() {
  v_uv = a_pos * 0.5 + 0.5;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;

uniform sampler2D u_tex;
uniform vec2 u_res;
uniform float u_fx;
uniform vec2 u_center;
uniform float u_mode;         // +1.0 = emulate, -1.0 = correct
uniform vec3 u_k;             // k1, k2, k3 (already scaled by dist_strength)
uniform vec2 u_p;             // p1, p2
uniform vec4 u_ca;            // r_scale-1, r_k1, b_scale-1, b_k1 (scaled by ca_strength)
uniform vec3 u_vig;           // v1, v2, v3
uniform float u_vig_strength;
uniform mat3 u_color_mat;
uniform float u_gamma;
uniform float u_color_strength;
uniform float u_halation;
uniform float u_swirl;
uniform float u_diff_view;
uniform float u_diff_gain;

in vec2 v_uv;
out vec4 fragColor;

vec3 srgbToLinear(vec3 c) {
  vec3 cl = clamp(c, 0.0, 1.0);
  return mix(cl / 12.92, pow((cl + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), cl));
}

vec3 linearToSrgb(vec3 c) {
  vec3 cl = clamp(c, 0.0, 1.0);
  return mix(12.92 * cl, 1.055 * pow(cl, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), cl));
}

vec2 mirrorUv(vec2 uv) {
  vec2 m = mod(uv, 2.0);
  return mix(m, 2.0 - m, step(vec2(1.0), m));
}

void main() {
  // Flip Y because WebGL texture coordinates have origin at bottom-left
  vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
  vec2 px = uv * u_res;
  vec2 cpx = u_center * u_res;
  float rMax = max(length(cpx), 1.0);

  vec2 dpx = px - cpx;
  float rNorm = length(dpx) / rMax;
  float rNorm2 = rNorm * rNorm;

  vec2 n = dpx / max(u_fx, 1.0);
  float r2 = dot(n, n);

  float radial = clamp(1.0 + u_k.x * r2 + u_k.y * r2 * r2 + u_k.z * r2 * r2 * r2, 0.25, 4.0);
  float baseScale = (u_mode > 0.0) ? (1.0 / radial) : radial;

  vec2 tanOff = vec2(
    2.0 * u_p.x * n.x * n.y + u_p.y * (r2 + 2.0 * n.x * n.x),
    u_p.x * (r2 + 2.0 * n.y * n.y) + 2.0 * u_p.y * n.x * n.y
  );
  if (u_mode > 0.0) tanOff = -tanOff;

  // Petzval / Helios Swirl
  vec2 nRot = n;
  if (abs(u_swirl) > 0.0001) {
    float sw = clamp((rNorm - 0.18) / 0.82, 0.0, 1.0);
    float theta = sw * sw * u_swirl * 0.35;
    float ct = cos(theta);
    float st = sin(theta);
    nRot = vec2(n.x * ct - n.y * st, n.x * st + n.y * ct);
  }

  float drR = u_ca.x + u_ca.y * rNorm2;
  float drB = u_ca.z + u_ca.w * rNorm2;

  float caR = 1.0 / clamp(1.0 + u_mode * drR, 0.80, 1.25);
  float caB = 1.0 / clamp(1.0 + u_mode * drB, 0.80, 1.25);

  vec2 uvR = mirrorUv((cpx + (nRot * (baseScale * caR) + tanOff) * u_fx) / u_res);
  vec2 uvG = mirrorUv((cpx + (nRot * baseScale + tanOff) * u_fx) / u_res);
  vec2 uvB = mirrorUv((cpx + (nRot * (baseScale * caB) + tanOff) * u_fx) / u_res);

  vec3 sampled = vec3(
    texture(u_tex, uvR).r,
    texture(u_tex, uvG).g,
    texture(u_tex, uvB).b
  );

  vec3 lin = srgbToLinear(sampled);

  // Linear Vignetting (bipolar: negative = anti-vignette)
  if (abs(u_vig_strength) > 0.0001) {
    float vc = clamp(1.0 + u_vig.x * rNorm2 + u_vig.y * rNorm2 * rNorm2 + u_vig.z * rNorm2 * rNorm2 * rNorm2, 0.12, 2.0);
    float gain = (u_mode > 0.0) ? pow(vc, u_vig_strength) : pow(vc, -u_vig_strength);
    lin *= gain;
  }

  // Color Matrix & Contrast Gamma
  if (abs(u_color_strength) > 0.0001) {
    lin = max(u_color_mat * lin, vec3(0.0));
    if (abs(u_gamma - 1.0) > 0.001) {
      lin = pow(clamp(lin, 0.0, 1.0), vec3(u_gamma));
    }
  }

  // Vintage Uncoated-Glass Halation (12-tap radial highlight bloom + warm tint + veiling glare)
  if (u_halation > 0.0001) {
    vec3 hlSum = vec3(0.0);
    float rad1 = 0.014;
    float rad2 = 0.032;
    for (int i = 0; i < 8; i++) {
      float ang = float(i) * 0.78539816;
      vec2 dir = vec2(cos(ang), sin(ang));
      vec3 s1 = srgbToLinear(texture(u_tex, mirrorUv(uvG + dir * rad1)).rgb);
      vec3 s2 = srgbToLinear(texture(u_tex, mirrorUv(uvG + dir * rad2)).rgb);
      hlSum += max(s1 - vec3(0.55), vec3(0.0)) * 0.65 + max(s2 - vec3(0.55), vec3(0.0)) * 0.35;
    }
    hlSum /= 8.0;
    vec3 halTint = vec3(1.0, 0.42, 0.18);
    lin += hlSum * halTint * (1.8 * u_halation) + vec3(0.012 * u_halation);
  }

  vec3 outSrgb = linearToSrgb(lin);

  if (u_diff_view > 0.5) {
    vec3 orig = texture(u_tex, uv).rgb;
    outSrgb = clamp(abs(outSrgb - orig) * u_diff_gain, 0.0, 1.0);
  }

  fragColor = vec4(outSrgb, 1.0);
}
`;

export function interpolateProfileSample(profile, focalMm, apertureF, focusBlend = 1.0) {
  const analyzed = (profile.samples || []).filter((s) => s.analyzed);
  if (!analyzed.length) {
    throw new Error(`Profile "${profile.metadata?.name || "Unnamed"}" has no analyzed samples.`);
  }
  if (analyzed.length === 1) return analyzed[0];

  const tLf = Math.log2(Math.max(focalMm, 1));
  const tLa = Math.log2(Math.max(apertureF, 0.5));
  const tFb = Math.max(0, Math.min(1, focusBlend));
  const tierPos = { near: 0.0, mid: 0.5, far: 1.0 };

  const weights = [];
  for (const s of analyzed) {
    const lf = Math.log2(Math.max(s.focal_length_mm, 1));
    const la = Math.log2(Math.max(s.aperture_fstop, 0.5));
    const fb = tierPos[s.focus_tier] ?? 1.0;
    const d2 = ((lf - tLf) * 2.5) ** 2 + ((la - tLa) * 0.8) ** 2 + ((fb - tFb) * 1.2) ** 2;
    if (d2 < 1e-9) return s;
    weights.push(1.0 / (d2 + 1e-6));
  }
  const sumW = weights.reduce((a, b) => a + b, 0);
  const w = weights.map((v) => v / sumW);
  const blend = (fn) => analyzed.reduce((acc, s, i) => acc + w[i] * fn(s), 0);

  const mat = [0, 1, 2].map((r) => [0, 1, 2].map((c) => blend((s) => s.color.matrix_3x3[r][c])));
  return {
    focal_length_mm: focalMm,
    aperture_fstop: apertureF,
    distortion: {
      k1: blend((s) => s.distortion.k1),
      k2: blend((s) => s.distortion.k2),
      k3: blend((s) => s.distortion.k3),
      p1: blend((s) => s.distortion.p1),
      p2: blend((s) => s.distortion.p2),
      fx: blend((s) => s.distortion.fx),
      cx: blend((s) => s.distortion.cx),
      cy: blend((s) => s.distortion.cy),
    },
    chromatic_aberration: {
      r_scale: blend((s) => s.chromatic_aberration.r_scale),
      b_scale: blend((s) => s.chromatic_aberration.b_scale),
      r_k1: blend((s) => s.chromatic_aberration.r_k1),
      b_k1: blend((s) => s.chromatic_aberration.b_k1),
    },
    vignetting: {
      v1: blend((s) => s.vignetting.v1),
      v2: blend((s) => s.vignetting.v2),
      v3: blend((s) => s.vignetting.v3),
    },
    color: {
      matrix_3x3: mat,
      contrast_gamma: blend((s) => s.color.contrast_gamma),
    },
  };
}

export function blendLensSamples(sa, sb, morph) {
  const t = Math.max(0, Math.min(1, morph));
  const lerp = (a, b) => (1 - t) * a + t * b;
  const mat = [0, 1, 2].map((r) =>
    [0, 1, 2].map((c) => lerp(sa.color.matrix_3x3[r][c], sb.color.matrix_3x3[r][c]))
  );
  return {
    focal_length_mm: lerp(sa.focal_length_mm, sb.focal_length_mm),
    aperture_fstop: lerp(sa.aperture_fstop, sb.aperture_fstop),
    distortion: {
      k1: lerp(sa.distortion.k1, sb.distortion.k1),
      k2: lerp(sa.distortion.k2, sb.distortion.k2),
      k3: lerp(sa.distortion.k3, sb.distortion.k3),
      p1: lerp(sa.distortion.p1, sb.distortion.p1),
      p2: lerp(sa.distortion.p2, sb.distortion.p2),
      fx: lerp(sa.distortion.fx, sb.distortion.fx),
      cx: lerp(sa.distortion.cx, sb.distortion.cx),
      cy: lerp(sa.distortion.cy, sb.distortion.cy),
    },
    chromatic_aberration: {
      r_scale: lerp(sa.chromatic_aberration.r_scale, sb.chromatic_aberration.r_scale),
      b_scale: lerp(sa.chromatic_aberration.b_scale, sb.chromatic_aberration.b_scale),
      r_k1: lerp(sa.chromatic_aberration.r_k1, sb.chromatic_aberration.r_k1),
      b_k1: lerp(sa.chromatic_aberration.b_k1, sb.chromatic_aberration.b_k1),
    },
    vignetting: {
      v1: lerp(sa.vignetting.v1, sb.vignetting.v1),
      v2: lerp(sa.vignetting.v2, sb.vignetting.v2),
      v3: lerp(sa.vignetting.v3, sb.vignetting.v3),
    },
    color: {
      matrix_3x3: mat,
      contrast_gamma: lerp(sa.color.contrast_gamma, sb.color.contrast_gamma),
    },
  };
}

function invert3x3(m) {
  const [a, b, c] = m[0];
  const [d, e, f] = m[1];
  const [g, h, i] = m[2];
  const det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(det) < 1e-6) {
    return [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ];
  }
  const inv = 1 / det;
  return [
    [(e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv],
    [(f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv],
    [(d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv],
  ];
}

export class WebGLLensRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { preserveDrawingBuffer: true, premultipliedAlpha: false });
    this.supported = Boolean(this.gl);
    this.texture = null;
    this.imgWidth = 0;
    this.imgHeight = 0;

    if (!this.supported) return;
    this._initGL();
  }

  _compile(type, src) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  _initGL() {
    const gl = this.gl;
    const vs = this._compile(gl.VERTEX_SHADER, VERT_SRC);
    const fs = this._compile(gl.FRAGMENT_SHADER, FRAG_SRC);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(gl.getProgramInfoLog(prog));
    }
    this.prog = prog;

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "a_pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    this.u = {};
    for (const name of [
      "u_tex", "u_res", "u_fx", "u_center", "u_mode",
      "u_k", "u_p", "u_ca", "u_vig", "u_vig_strength",
      "u_color_mat", "u_gamma", "u_color_strength",
      "u_halation", "u_swirl", "u_diff_view", "u_diff_gain",
    ]) {
      this.u[name] = gl.getUniformLocation(prog, name);
    }
  }

  setImage(source) {
    if (!this.supported) return;
    const gl = this.gl;
    this.imgWidth = source.naturalWidth || source.videoWidth || source.width;
    this.imgHeight = source.naturalHeight || source.videoHeight || source.height;
    this.canvas.width = this.imgWidth;
    this.canvas.height = this.imgHeight;

    if (!this.texture) this.texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
  }

  render(sample, metadata, opts) {
    if (!this.supported || !this.texture) return;
    const gl = this.gl;
    gl.viewport(0, 0, this.imgWidth, this.imgHeight);
    gl.useProgram(this.prog);

    const iso = (opts.isolate || "all").toLowerCase();
    const pick = (name, val) => (iso === "all" || iso === name ? val : 0);

    const distS = pick("distortion", opts.distortion ?? 1.0);
    const caS = pick("ca", opts.ca ?? 1.0);
    const vigS = pick("vignette", opts.vignette ?? 1.0);
    const colS = pick("color", opts.color ?? 1.0);
    const halS = pick("halation", opts.halation ?? 0.0);
    const swS = pick("swirl", opts.swirl ?? 0.0);

    const isEmulate = (opts.mode || "emulate") === "emulate";
    const sensorW = metadata?.sensor_width_mm || 36.0;
    const fx = Math.max(this.imgWidth * 0.25, this.imgWidth * (sample.focal_length_mm / sensorW));

    let m = sample.color.matrix_3x3;
    if (!isEmulate) m = invert3x3(m);
    // Blend identity -> m by colS, pack column-major for GLSL mat3
    const bMat = [0, 1, 2].map((r) =>
      [0, 1, 2].map((c) => (r === c ? 1 - colS : 0) + m[r][c] * colS)
    );
    const colMajor = new Float32Array([
      bMat[0][0], bMat[1][0], bMat[2][0],
      bMat[0][1], bMat[1][1], bMat[2][1],
      bMat[0][2], bMat[1][2], bMat[2][2],
    ]);

    const g = sample.color.contrast_gamma || 1.0;
    const effGamma = isEmulate
      ? 1.0 + (g - 1.0) * colS
      : 1.0 / Math.max(1.0 + (g - 1.0) * colS, 0.3);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(this.u.u_tex, 0);
    gl.uniform2f(this.u.u_res, this.imgWidth, this.imgHeight);
    gl.uniform1f(this.u.u_fx, fx);
    gl.uniform2f(this.u.u_center, sample.distortion.cx ?? 0.5, sample.distortion.cy ?? 0.5);
    gl.uniform1f(this.u.u_mode, isEmulate ? 1.0 : -1.0);
    gl.uniform3f(
      this.u.u_k,
      sample.distortion.k1 * distS,
      sample.distortion.k2 * distS,
      sample.distortion.k3 * distS
    );
    gl.uniform2f(this.u.u_p, sample.distortion.p1 * distS, sample.distortion.p2 * distS);
    gl.uniform4f(
      this.u.u_ca,
      (sample.chromatic_aberration.r_scale - 1.0) * caS,
      sample.chromatic_aberration.r_k1 * caS,
      (sample.chromatic_aberration.b_scale - 1.0) * caS,
      sample.chromatic_aberration.b_k1 * caS
    );
    gl.uniform3f(this.u.u_vig, sample.vignetting.v1, sample.vignetting.v2, sample.vignetting.v3);
    gl.uniform1f(this.u.u_vig_strength, vigS);
    gl.uniformMatrix3fv(this.u.u_color_mat, false, colMajor);
    gl.uniform1f(this.u.u_gamma, effGamma);
    gl.uniform1f(this.u.u_color_strength, colS);
    gl.uniform1f(this.u.u_halation, halS);
    gl.uniform1f(this.u.u_swirl, swS);
    gl.uniform1f(this.u.u_diff_view, opts.differenceView ? 1.0 : 0.0);
    gl.uniform1f(this.u.u_diff_gain, opts.differenceGain ?? 4.0);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }
}
