import {
  WebGLLensRenderer,
  blendLensSamples,
  interpolateProfileSample,
} from "./webgl_lens.js";
import { decodeImageToRGBA, inspectPixelShiftFiles } from "./pixelshift_browser.js";
import { createPatchbayController } from "./patchbay_ui.js";

/* ---------------- Service Worker (PWA) ---------------- */
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}

/* ---------------- Zoom / Pan Canvas Controller ---------------- */
function attachZoomPan(stageEl, canvasEl, resetBtn) {
  let scale = 1;
  let tx = 0;
  let ty = 0;
  const pointers = new Map();
  let lastDist = null;
  let lastMid = null;

  const apply = () => {
    canvasEl.style.transform = `translate(${tx}px, ${ty}px) scale(${scale})`;
  };

  const reset = () => {
    scale = 1;
    tx = 0;
    ty = 0;
    apply();
  };

  stageEl.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      scale = Math.max(0.25, Math.min(12, scale * factor));
      apply();
    },
    { passive: false }
  );

  stageEl.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".stage-toolbar")) return;
    stageEl.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    lastDist = null;
    lastMid = null;
  });

  stageEl.addEventListener("pointermove", (e) => {
    if (!pointers.has(e.pointerId)) return;
    const prev = pointers.get(e.pointerId);
    const cur = { x: e.clientX, y: e.clientY };
    pointers.set(e.pointerId, cur);

    if (pointers.size === 1) {
      tx += cur.x - prev.x;
      ty += cur.y - prev.y;
      apply();
    } else if (pointers.size === 2) {
      const pts = Array.from(pointers.values());
      const dist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const mid = { x: (pts[0].x + pts[1].x) / 2, y: (pts[0].y + pts[1].y) / 2 };
      if (lastDist && dist > 1) {
        scale = Math.max(0.25, Math.min(12, scale * (dist / lastDist)));
      }
      if (lastMid) {
        tx += mid.x - lastMid.x;
        ty += mid.y - lastMid.y;
      }
      lastDist = dist;
      lastMid = mid;
      apply();
    }
  });

  const endPointer = (e) => {
    pointers.delete(e.pointerId);
    lastDist = null;
    lastMid = null;
  };
  stageEl.addEventListener("pointerup", endPointer);
  stageEl.addEventListener("pointercancel", endPointer);

  if (resetBtn) resetBtn.addEventListener("click", reset);
  return { reset };
}

/* ---------------- Workspace & Mobile Nav ---------------- */
const wsTabs = document.querySelectorAll(".ws-tab");
const workspaces = {
  compositor: document.getElementById("ws-compositor"),
  patchbay: document.getElementById("ws-patchbay"),
  lens: document.getElementById("ws-lens"),
  stack: document.getElementById("ws-stack"),
};
const mobileNav = document.getElementById("mobile-nav");

wsTabs.forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.ws;
    wsTabs.forEach((b) => b.classList.toggle("active", b === btn));
    Object.entries(workspaces).forEach(([k, el]) => el.classList.toggle("active", k === target));
    mobileNav.classList.toggle("hidden", target !== "compositor");
    if (target === "lens") renderWebGLLens();
    if (target === "patchbay" && patchbay) patchbay.onTabShown();
  });
});

document.querySelectorAll(".mob-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mob-btn").forEach((b) => b.classList.toggle("active", b === btn));
    workspaces.compositor.dataset.mobilePane = btn.dataset.mob;
  });
});

/* ---------------- Shared Helpers ---------------- */
function downloadCanvasPng(canvas, filename) {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  }, "image/png");
}

function makeDemoGridCanvas(w = 960, h = 640, variant = 0) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");

  const grad = ctx.createLinearGradient(0, 0, w, h);
  if (variant === 0) {
    grad.addColorStop(0, "#120624");
    grad.addColorStop(0.5, "#2b1055");
    grad.addColorStop(1, "#09203f");
  } else if (variant === 1) {
    grad.addColorStop(0, "#051923");
    grad.addColorStop(0.5, "#1b4332");
    grad.addColorStop(1, "#3c096c");
  } else {
    grad.addColorStop(0, "#240046");
    grad.addColorStop(0.5, "#5a189a");
    grad.addColorStop(1, "#003566");
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Crisp grid lines for seeing distortion & CA immediately
  ctx.strokeStyle = variant === 0 ? "#00ffff" : variant === 1 ? "#ff00ff" : "#ffee32";
  ctx.lineWidth = 2;
  const step = 48;
  for (let x = step; x < w; x += step) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
    ctx.stroke();
  }
  for (let y = step; y < h; y += step) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }

  // Bright Vaporwave sun (shows off halation & swirl!)
  const sunX = w / 2 + (variant - 1) * 28;
  const sunY = h / 2 - 20;
  const sunGrad = ctx.createLinearGradient(sunX, sunY - 120, sunX, sunY + 120);
  sunGrad.addColorStop(0, "#ffffff");
  sunGrad.addColorStop(0.4, "#ff99ff");
  sunGrad.addColorStop(1, "#ff2288");
  ctx.fillStyle = sunGrad;
  ctx.beginPath();
  ctx.arc(sunX, sunY, 115, 0, Math.PI * 2);
  ctx.fill();

  return c;
}

/* ======================================================================
   WORKSPACE 1: COMPOSITOR (Pyodide WASM Worker)
   ====================================================================== */
const engineBadge = document.getElementById("engine-badge");
const bootBar = document.getElementById("boot-bar");
const bootProgress = document.getElementById("boot-progress");
const bootText = document.getElementById("boot-text");

const modeListEl = document.getElementById("mode-list");
const modeSearchEl = document.getElementById("mode-search");
const paramsFormEl = document.getElementById("params-form");
const compCanvas = document.getElementById("comp-canvas");
const compCtx = compCanvas.getContext("2d");
const compOverlay = document.getElementById("comp-overlay");
const compPerf = document.getElementById("comp-perf");
const compLoader = document.getElementById("comp-loader");
const compLoaderText = document.getElementById("comp-loader-text");
const previewResEl = document.getElementById("preview-res");

function setCompLoading(active, message = "Processing...") {
  compLoader.hidden = !active;
  if (active) compLoaderText.textContent = message;
}

attachZoomPan(
  document.getElementById("comp-stage"),
  compCanvas,
  document.getElementById("comp-reset-view")
);

function defaultChannelTransform() {
  return { x: 0, y: 0, rot: 0, fill: "Black", ev: 0, temp: 0, tint: 0, contrast: 1, sat: 1 };
}

const compState = {
  workerReady: false,
  modes: [],
  activeMode: null,
  inspectorChannel: null,
  channels: { R: null, G: null, B: null }, // { canvas (full-res), width, height }
  savedChannels: null, // snapshot before Load Demo Pattern so user can undo
  demoActive: false,
  transforms: {
    R: defaultChannelTransform(),
    G: defaultChannelTransform(),
    B: defaultChannelTransform(),
  },
  params: {},
  reqId: 0,
  debounceTimer: null,
};

const worker = new Worker("./worker.js");
const patchbay = createPatchbayController({
  worker,
  makeDemoGridCanvas,
  downloadCanvasPng,
});

worker.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === "status") {
    bootText.textContent = msg.message;
    if (msg.progress !== null) bootProgress.value = msg.progress;
    return;
  }
  if (msg.type === "ready") {
    compState.workerReady = true;
    compState.modes = msg.modes;
    engineBadge.textContent = `WASM: ${msg.modes.length} Modes`;
    engineBadge.classList.add("ready");
    bootBar.classList.add("hidden");
    renderModeList();
    if (msg.modes.length > 0) selectMode(msg.modes[0].name);
    if (msg.patchbay) patchbay.initFromCatalog(msg.patchbay);
    return;
  }
  if (msg.type === "patch_graph") {
    patchbay.onGraphUpdate(msg);
    return;
  }
  if (msg.type === "patch_eval_result") {
    patchbay.onEvalResult(msg);
    return;
  }
  if (msg.type === "patch_error") {
    patchbay.onError(msg);
    return;
  }
  if (msg.type === "modes_updated") {
    compState.modes = msg.modes;
    renderModeList();
    if (compState.activeMode) selectMode(compState.activeMode.name);
    return;
  }
  if (msg.type === "result") {
    if (msg.id >= compState.reqId) setCompLoading(false);
    const arr = new Uint8ClampedArray(msg.buffer);
    const imgData = new ImageData(arr, msg.width, msg.height);
    if (msg.isExport) {
      const expCanvas = document.createElement("canvas");
      expCanvas.width = msg.width;
      expCanvas.height = msg.height;
      expCanvas.getContext("2d").putImageData(imgData, 0, 0);
      const slug = (compState.activeMode?.name || "vaporwave").toLowerCase().replace(/\s+/g, "_");
      downloadCanvasPng(expCanvas, `${slug}_output.png`);
      compPerf.textContent = `Exported ${msg.width}x${msg.height} (${msg.elapsedMs}ms)`;
    } else {
      compCanvas.width = msg.width;
      compCanvas.height = msg.height;
      compCtx.putImageData(imgData, 0, 0);
      compOverlay.hidden = true;
      compPerf.textContent = `${msg.width}x${msg.height} · ${msg.elapsedMs}ms`;
    }
    return;
  }
  if (msg.type === "stack4_result") {
    stackLoader.hidden = true;
    const arr = new Uint8ClampedArray(msg.buffer);
    const imgData = new ImageData(arr, msg.width, msg.height);
    stackCanvas.width = msg.width;
    stackCanvas.height = msg.height;
    stackCanvas.getContext("2d").putImageData(imgData, 0, 0);
    stackOverlay.hidden = true;
    stackExportBtn.disabled = false;
    stackRunBtn.disabled = false;
    stackPerf.textContent = `${msg.width}x${msg.height} · ${msg.elapsedMs}ms`;
    return;
  }
  if (msg.type === "error") {
    setCompLoading(false);
    if (typeof stackLoader !== "undefined") stackLoader.hidden = true;
    if (!compState.workerReady) {
      engineBadge.textContent = "WASM: Offline";
      engineBadge.classList.add("error");
      bootText.textContent = `Pyodide unavailable (${msg.message}). WebGL2 Lens Lab still works 100% locally!`;
    } else {
      compOverlay.textContent = `Error: ${msg.message}`;
      compOverlay.hidden = false;
      stackRunBtn.disabled = false;
    }
  }
};

worker.postMessage({ type: "init" });

function renderModeList() {
  const q = modeSearchEl.value.trim().toLowerCase();
  modeListEl.innerHTML = "";
  for (const m of compState.modes) {
    if (q && !m.name.toLowerCase().includes(q)) continue;
    const li = document.createElement("li");
    li.className = "mode-item" + (compState.activeMode?.name === m.name ? " active" : "");
    li.textContent = m.name;
    li.role = "option";
    li.addEventListener("click", () => {
      selectMode(m.name);
      // On mobile, jump straight to canvas after picking a mode
      if (window.innerWidth <= 900) {
        workspaces.compositor.dataset.mobilePane = "canvas";
        document.querySelectorAll(".mob-btn").forEach((b) => b.classList.toggle("active", b.dataset.mob === "canvas"));
      }
    });
    modeListEl.appendChild(li);
  }
}

modeSearchEl.addEventListener("input", renderModeList);

function getActiveRequiredChannels() {
  const m = compState.activeMode;
  if (!m) return [];
  if (m.req_channels.length === 1 && m.req_channels[0] === "dynamic") {
    const req = [];
    for (const p of m.params) {
      if (p.type === "source") {
        req.push(String(compState.params[p.name] || p.spec));
      }
    }
    return req;
  }
  return m.req_channels;
}

function updateChannelHighlights() {
  const req = new Set(getActiveRequiredChannels());
  document.querySelectorAll(".channel-card").forEach((card) => {
    const ch = card.dataset.ch;
    card.classList.toggle("active-ch", req.has(ch));
    card.classList.toggle("inactive-ch", req.size > 0 && !req.has(ch));
  });
}

function selectMode(name) {
  const mode = compState.modes.find((m) => m.name === name);
  if (!mode) return;
  compState.activeMode = mode;
  compState.params = {};
  renderModeList();
  renderParamsForm(mode);
  updateChannelHighlights();
  scheduleProcess();
}

function renderParamsForm(mode) {
  paramsFormEl.innerHTML = "";
  if (!mode.params.length) {
    paramsFormEl.innerHTML = '<p class="muted">No parameters for this mode.</p>';
    return;
  }

  for (const p of mode.params) {
    const wrap = document.createElement("div");
    wrap.className = "field";

    if (p.type === "combo" || p.type === "source") {
      const lbl = document.createElement("label");
      lbl.textContent = p.name;
      lbl.title = p.help || "";
      const sel = document.createElement("select");
      const opts = p.type === "source" ? ["R", "G", "B"] : p.spec;
      for (const opt of opts) {
        const o = document.createElement("option");
        o.value = String(opt);
        o.textContent = String(opt);
        sel.appendChild(o);
      }
      if (p.type === "source") sel.value = String(p.spec);
      compState.params[p.name] = sel.value;
      sel.addEventListener("change", () => {
        const v = sel.value;
        compState.params[p.name] = /^\d+$/.test(v) ? Number(v) : v;
        if (p.type === "source") updateChannelHighlights();
        scheduleProcess();
      });
      wrap.append(lbl, sel);
    } else if (p.type === "spin" || p.type === "float_slider") {
      const isFloat = p.type === "float_slider";
      const min = isFloat ? Math.round(p.spec[0] * 100) : p.spec[0];
      const max = isFloat ? Math.round(p.spec[1] * 100) : p.spec[1];
      const def = isFloat ? Math.round(p.spec[2] * 100) : p.spec[2];
      compState.params[p.name] = def;

      const row = document.createElement("div");
      row.className = "field-row";
      const lbl = document.createElement("label");
      lbl.textContent = p.name;
      lbl.title = p.help || "";
      const valSpan = document.createElement("span");
      valSpan.textContent = isFloat ? (def / 100).toFixed(2) : String(def);
      row.append(lbl, valSpan);

      const range = document.createElement("input");
      range.type = "range";
      range.min = String(min);
      range.max = String(max);
      range.value = String(def);
      range.addEventListener("input", () => {
        const v = Number(range.value);
        compState.params[p.name] = v;
        valSpan.textContent = isFloat ? (v / 100).toFixed(2) : String(v);
        scheduleProcess();
      });
      wrap.append(row, range);
    } else if (p.type === "check") {
      compState.params[p.name] = Boolean(p.spec);
      const lbl = document.createElement("label");
      lbl.className = "check-label";
      lbl.title = p.help || "";
      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = Boolean(p.spec);
      chk.addEventListener("change", () => {
        compState.params[p.name] = chk.checked;
        scheduleProcess();
      });
      const sp = document.createElement("span");
      sp.textContent = p.name;
      lbl.append(chk, sp);
      wrap.append(lbl);
    }

    paramsFormEl.appendChild(wrap);
  }
}

async function loadChannelFile(ch, file) {
  const bitmap = await createImageBitmap(file);
  const c = document.createElement("canvas");
  c.width = bitmap.width;
  c.height = bitmap.height;
  c.getContext("2d").drawImage(bitmap, 0, 0);
  bitmap.close();
  setChannelCanvas(ch, c);
}

const chInspector = document.getElementById("ch-inspector");
const inspectorTitle = document.getElementById("inspector-title");
const inspFillEl = document.getElementById("insp-fill");

const INSP_WHEEL_BASE_STEP = {
  x: 1.0,
  y: 1.0,
  rot: 1.0,
  ev: 0.1,
  temp: 1.0,
  tint: 1.0,
  contrast: 0.05,
  sat: 0.05,
};

function getChannelXYBounds(ch) {
  const entry = compState.channels[ch];
  if (!entry) return { x: 500, y: 500 };
  return {
    x: Math.round((entry.width / 2) * 100) / 100,
    y: Math.round((entry.height / 2) * 100) / 100,
  };
}

function syncInspectorUI() {
  const ch = compState.inspectorChannel;
  document.querySelectorAll("[data-ch-toggle]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.chToggle === ch);
  });
  document.querySelectorAll("[data-insp-ch]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.inspCh === ch);
  });

  if (!ch) {
    chInspector.hidden = true;
    return;
  }

  chInspector.hidden = false;
  inspectorTitle.textContent = `CHANNEL ${ch} ADJUST`;

  const bounds = getChannelXYBounds(ch);
  const tr = compState.transforms[ch];

  for (const key of ["x", "y"]) {
    const lim = bounds[key];
    const numEl = document.querySelector(`[data-insp-num="${key}"]`);
    const slEl = document.querySelector(`[data-insp-slider="${key}"]`);
    numEl.min = String(-lim);
    numEl.max = String(lim);
    slEl.min = String(-lim);
    slEl.max = String(lim);
    tr[key] = Math.round(Math.max(-lim, Math.min(lim, tr[key])) * 100) / 100;
  }

  for (const key of Object.keys(INSP_WHEEL_BASE_STEP)) {
    const numEl = document.querySelector(`[data-insp-num="${key}"]`);
    const slEl = document.querySelector(`[data-insp-slider="${key}"]`);
    if (numEl && slEl) {
      numEl.value = String(tr[key]);
      slEl.value = String(tr[key]);
    }
  }
  inspFillEl.value = tr.fill;
}

function openChannelInspector(ch, toggleIfSame = true) {
  if (toggleIfSame && compState.inspectorChannel === ch) {
    compState.inspectorChannel = null;
  } else {
    compState.inspectorChannel = ch;
    // On mobile, switch to PARAMS pane so the inspector is immediately visible
    if (window.innerWidth <= 900) {
      workspaces.compositor.dataset.mobilePane = "params";
      document.querySelectorAll(".mob-btn").forEach((b) => b.classList.toggle("active", b.dataset.mob === "params"));
    }
  }
  syncInspectorUI();
}

function updateChannelThumbnail(ch) {
  const entry = compState.channels[ch];
  const img = document.getElementById(`thumb-${ch}`);
  const placeholder = img.parentElement.querySelector(".thumb-placeholder");
  if (!entry) {
    img.hidden = true;
    img.removeAttribute("src");
    placeholder.hidden = false;
    return;
  }
  const tr = compState.transforms[ch];

  const maxW = 640;
  const scale = Math.min(1, maxW / Math.max(entry.width, entry.height));
  const tw = Math.max(2, Math.round(entry.width * scale));
  const th = Math.max(2, Math.round(entry.height * scale));

  const outC = document.createElement("canvas");
  outC.width = tw;
  outC.height = th;
  const ctx = outC.getContext("2d");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";

  // 1. Apply proportional X, Y, Rotate, and Fill mode
  const dx = (tr.x || 0) * scale;
  const dy = (tr.y || 0) * scale;
  const rad = -((tr.rot || 0) * Math.PI) / 180; // match cv2.getRotationMatrix2D CCW positive angle

  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, tw, th);
  ctx.save();
  ctx.translate(tw / 2 + dx, th / 2 + dy);
  ctx.rotate(rad);

  if (tr.fill === "Wrap" || tr.fill === "Reflect") {
    for (let ty = -1; ty <= 1; ty++) {
      for (let tx = -1; tx <= 1; tx++) {
        ctx.save();
        ctx.translate(tx * tw, ty * th);
        if (tr.fill === "Reflect") {
          ctx.scale(tx !== 0 ? -1 : 1, ty !== 0 ? -1 : 1);
        }
        ctx.drawImage(entry.canvas, -tw / 2, -th / 2, tw, th);
        ctx.restore();
      }
    }
  } else {
    ctx.drawImage(entry.canvas, -tw / 2, -th / 2, tw, th);
  }
  ctx.restore();

  // 2. Apply Exposure EV, WB Temp/Tint, Contrast, and Saturation (matching core.pipeline.adjust_channel_tone)
  const ev = tr.ev || 0;
  const temp = tr.temp || 0;
  const tint = tr.tint || 0;
  const contrast = tr.contrast ?? 1;
  const sat = tr.sat ?? 1;

  if (
    Math.abs(ev) >= 1e-4 ||
    Math.abs(temp) >= 1e-4 ||
    Math.abs(tint) >= 1e-4 ||
    Math.abs(contrast - 1) >= 1e-4 ||
    Math.abs(sat - 1) >= 1e-4
  ) {
    const imgData = ctx.getImageData(0, 0, tw, th);
    const d = imgData.data;
    const expGain = Math.pow(2, ev);
    const t = Math.max(-100, Math.min(100, temp)) / 100;
    const gShift = Math.max(-100, Math.min(100, tint)) / 100;
    const rGain = expGain * Math.pow(2, 0.55 * t + 0.25 * gShift);
    const gGain = expGain * Math.pow(2, -0.45 * gShift);
    const bGain = expGain * Math.pow(2, -0.55 * t + 0.25 * gShift);

    for (let i = 0; i < d.length; i += 4) {
      let r = (d[i] / 255) * rGain;
      let g = (d[i + 1] / 255) * gGain;
      let b = (d[i + 2] / 255) * bGain;

      if (Math.abs(contrast - 1) >= 1e-4) {
        r = (r - 0.5) * contrast + 0.5;
        g = (g - 0.5) * contrast + 0.5;
        b = (b - 0.5) * contrast + 0.5;
      }
      if (Math.abs(sat - 1) >= 1e-4) {
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        r = lum + (r - lum) * sat;
        g = lum + (g - lum) * sat;
        b = lum + (b - lum) * sat;
      }

      d[i] = Math.max(0, Math.min(255, Math.round(r * 255)));
      d[i + 1] = Math.max(0, Math.min(255, Math.round(g * 255)));
      d[i + 2] = Math.max(0, Math.min(255, Math.round(b * 255)));
    }
    ctx.putImageData(imgData, 0, 0);
  }

  img.src = outC.toDataURL("image/jpeg", 0.92);
  img.hidden = false;
  placeholder.hidden = true;
}

function setInspectorValue(key, rawVal, sourceEl = null) {
  const ch = compState.inspectorChannel;
  if (!ch) return;
  const numEl = document.querySelector(`[data-insp-num="${key}"]`);
  const slEl = document.querySelector(`[data-insp-slider="${key}"]`);
  if (!numEl || !slEl) return;

  const min = Number(slEl.min);
  const max = Number(slEl.max);
  const clamped = Math.max(min, Math.min(max, rawVal));
  const rounded = Math.round(clamped * 100) / 100;

  compState.transforms[ch][key] = rounded;
  if (sourceEl !== numEl) numEl.value = String(rounded);
  if (sourceEl !== slEl) slEl.value = String(rounded);
  updateChannelThumbnail(ch);
  scheduleProcess();
}

function setChannelCanvas(ch, canvas, fromDemo = false) {
  if (!fromDemo && compState.demoActive) {
    compState.demoActive = false;
    compState.savedChannels = null;
    compDemoBtn.textContent = "LOAD DEMO PATTERN";
  }
  compState.channels[ch] = canvas ? { canvas, width: canvas.width, height: canvas.height } : null;
  if (compState.inspectorChannel === ch) syncInspectorUI();
  updateChannelThumbnail(ch);
  scheduleProcess();
}

document.querySelectorAll("[data-ch-input]").forEach((input) => {
  const ch = input.dataset.chInput;
  input.addEventListener("change", () => {
    if (input.files?.[0]) loadChannelFile(ch, input.files[0]);
  });
});

document.querySelectorAll("[data-ch-drop]").forEach((box) => {
  const ch = box.dataset.chDrop;
  box.addEventListener("click", () => {
    document.querySelector(`[data-ch-input="${ch}"]`).click();
  });
});

document.querySelectorAll("[data-ch-toggle]").forEach((btn) => {
  btn.addEventListener("click", () => {
    openChannelInspector(btn.dataset.chToggle, true);
  });
});

document.querySelectorAll("[data-insp-ch]").forEach((btn) => {
  btn.addEventListener("click", () => {
    openChannelInspector(btn.dataset.inspCh, false);
  });
});

document.getElementById("inspector-close").addEventListener("click", () => {
  compState.inspectorChannel = null;
  syncInspectorUI();
});

document.getElementById("inspector-reset").addEventListener("click", () => {
  const ch = compState.inspectorChannel;
  if (!ch) return;
  compState.transforms[ch] = defaultChannelTransform();
  syncInspectorUI();
  updateChannelThumbnail(ch);
  scheduleProcess();
});

document.querySelectorAll("[data-insp-wrap]").forEach((wrap) => {
  const key = wrap.dataset.inspWrap;
  const numEl = wrap.querySelector(`[data-insp-num="${key}"]`);
  const slEl = wrap.querySelector(`[data-insp-slider="${key}"]`);

  slEl.addEventListener("input", () => {
    setInspectorValue(key, Number(slEl.value), slEl);
  });

  numEl.addEventListener("input", () => {
    const parsed = parseFloat(numEl.value);
    if (!Number.isNaN(parsed)) {
      setInspectorValue(key, parsed, numEl);
    }
  });

  numEl.addEventListener("blur", () => {
    const parsed = parseFloat(numEl.value);
    const fallback = key === "contrast" || key === "sat" ? 1 : 0;
    setInspectorValue(key, Number.isNaN(parsed) ? fallback : parsed);
  });

  // Mouse wheel scroll over any transform or tone row adjusts value cleanly
  wrap.addEventListener(
    "wheel",
    (e) => {
      const ch = compState.inspectorChannel;
      if (!ch) return;
      e.preventDefault();
      const dir = e.deltaY < 0 ? 1 : -1;
      const base = INSP_WHEEL_BASE_STEP[key] ?? 1.0;
      const step = e.altKey ? 0.01 : e.shiftKey ? Math.max(0.01, base * 0.1) : base;
      const cur = compState.transforms[ch][key] ?? 0;
      setInspectorValue(key, cur + dir * step);
    },
    { passive: false }
  );
});

inspFillEl.addEventListener("change", () => {
  const ch = compState.inspectorChannel;
  if (!ch) return;
  compState.transforms[ch].fill = inspFillEl.value;
  updateChannelThumbnail(ch);
  scheduleProcess();
});

inspFillEl.addEventListener(
  "wheel",
  (e) => {
    const ch = compState.inspectorChannel;
    if (!ch) return;
    e.preventDefault();
    const dir = e.deltaY < 0 ? -1 : 1;
    const next = (inspFillEl.selectedIndex + dir + inspFillEl.options.length) % inspFillEl.options.length;
    inspFillEl.selectedIndex = next;
    compState.transforms[ch].fill = inspFillEl.value;
    updateChannelThumbnail(ch);
    scheduleProcess();
  },
  { passive: false }
);

const compDemoBtn = document.getElementById("comp-demo-btn");
compDemoBtn.addEventListener("click", () => {
  if (!compState.demoActive) {
    // Save current user channels so they can restore them with one click
    compState.savedChannels = {
      R: compState.channels.R,
      G: compState.channels.G,
      B: compState.channels.B,
    };
    compState.demoActive = true;
    compDemoBtn.textContent = "RESTORE MY IMAGES";
    setChannelCanvas("R", makeDemoGridCanvas(720, 480, 0), true);
    setChannelCanvas("G", makeDemoGridCanvas(720, 480, 1), true);
    setChannelCanvas("B", makeDemoGridCanvas(720, 480, 2), true);
  } else {
    const prev = compState.savedChannels || { R: null, G: null, B: null };
    compState.demoActive = false;
    compState.savedChannels = null;
    compDemoBtn.textContent = "LOAD DEMO PATTERN";
    for (const ch of ["R", "G", "B"]) {
      compState.channels[ch] = prev[ch] || null;
      updateChannelThumbnail(ch);
    }
    if (compState.inspectorChannel) syncInspectorUI();
    scheduleProcess();
  }
});

function extractChannelRGBA(ch, maxDim) {
  const entry = compState.channels[ch];
  if (!entry) return null;
  let { width, height } = entry;
  let src = entry.canvas;
  if (maxDim > 0 && Math.max(width, height) > maxDim) {
    const sc = maxDim / Math.max(width, height);
    width = Math.max(1, Math.round(width * sc));
    height = Math.max(1, Math.round(height * sc));
    const tmp = document.createElement("canvas");
    tmp.width = width;
    tmp.height = height;
    tmp.getContext("2d").drawImage(src, 0, 0, width, height);
    src = tmp;
  }
  const data = src.getContext("2d").getImageData(0, 0, width, height).data;
  const copy = new Uint8Array(data);
  return { width, height, buffer: copy.buffer };
}

function runCompositor(isExport = false) {
  if (!compState.workerReady || !compState.activeMode) return;
  const req = getActiveRequiredChannels();
  for (const ch of req) {
    if (!compState.channels[ch]) {
      compOverlay.textContent = `MISSING IMAGE IN CHANNEL ${ch}`;
      compOverlay.hidden = false;
      return;
    }
  }

  const maxDim = isExport ? 0 : Number(previewResEl.value);
  const channelsPayload = {};
  const scaledTransforms = {};
  const transfer = [];
  for (const ch of ["R", "G", "B"]) {
    const payload = extractChannelRGBA(ch, maxDim);
    channelsPayload[ch] = payload;
    const tr = compState.transforms[ch];
    if (payload && compState.channels[ch]) {
      const sx = payload.width / compState.channels[ch].width;
      const sy = payload.height / compState.channels[ch].height;
      scaledTransforms[ch] = {
        ...tr,
        x: tr.x * sx,
        y: tr.y * sy,
      };
      transfer.push(payload.buffer);
    } else {
      scaledTransforms[ch] = { ...tr };
    }
  }

  const id = ++compState.reqId;
  const resTag = isExport ? "Full-Res Export" : maxDim === 0 ? "Full Resolution" : `${maxDim}px Preview`;
  setCompLoading(true, `Processing ${compState.activeMode.name} (${resTag})...`);
  compPerf.textContent = isExport ? "Exporting full-res..." : "Processing...";
  worker.postMessage(
    {
      type: "process",
      id,
      isExport,
      modeName: compState.activeMode.name,
      channels: channelsPayload,
      transforms: scaledTransforms,
      params: compState.params,
    },
    transfer
  );
}

function scheduleProcess() {
  clearTimeout(compState.debounceTimer);
  compState.debounceTimer = setTimeout(() => runCompositor(false), 75);
}

previewResEl.addEventListener("change", () => runCompositor(false));
document.getElementById("btn-reprocess").addEventListener("click", () => runCompositor(false));
document.getElementById("btn-export-comp").addEventListener("click", () => runCompositor(true));

/* ======================================================================
   WORKSPACE 2: REAL-TIME WEBGL2 LENS LAB (60fps GPU)
   ====================================================================== */
const lensCanvas = document.getElementById("lens-canvas");
const lensOverlay = document.getElementById("lens-overlay");
const lensPerf = document.getElementById("lens-perf");
const lensRenderer = new WebGLLensRenderer(lensCanvas);

attachZoomPan(
  document.getElementById("lens-stage"),
  lensCanvas,
  document.getElementById("lens-reset-view")
);

const lensProfiles = new Map(); // filename -> parsed JSON profile

const lensProfileASel = document.getElementById("lens-profile-a");
const lensProfileBSel = document.getElementById("lens-profile-b");

function refreshLensSelectors() {
  const prevA = lensProfileASel.value;
  const prevB = lensProfileBSel.value;
  lensProfileASel.innerHTML = "";
  lensProfileBSel.innerHTML = '<option value="">(None)</option>';
  for (const [fname, prof] of lensProfiles.entries()) {
    const label = prof.metadata?.name || fname;
    const oA = new Option(label, fname);
    const oB = new Option(label, fname);
    lensProfileASel.add(oA);
    lensProfileBSel.add(oB);
  }
  if (prevA && lensProfiles.has(prevA)) lensProfileASel.value = prevA;
  if (prevB && lensProfiles.has(prevB)) lensProfileBSel.value = prevB;
}

async function loadBundledLensProfiles() {
  try {
    const res = await fetch("./py/manifest.json");
    if (!res.ok) return;
    const manifest = await res.json();
    for (const rel of manifest.lens_profiles || []) {
      const pr = await fetch(`./py/${rel}`);
      if (!pr.ok) continue;
      const json = await pr.json();
      const fname = rel.split("/").pop();
      lensProfiles.set(fname, json);
    }
    refreshLensSelectors();
    // Load instant demo grid so user can scrub WebGL2 Lens Lab immediately
    lensRenderer.setImage(makeDemoGridCanvas(960, 640, 0));
    renderWebGLLens();
  } catch (err) {
    console.warn("Could not preload lens profiles:", err);
  }
}

function renderWebGLLens() {
  if (!lensRenderer.supported) {
    lensOverlay.hidden = false;
    return;
  }
  const keyA = lensProfileASel.value;
  if (!keyA || !lensProfiles.has(keyA)) return;

  const t0 = performance.now();
  const profA = lensProfiles.get(keyA);
  const fMm = profA.metadata?.min_focal_mm || 35;
  const fStop = profA.metadata?.min_aperture_f || 1.8;
  let sample = interpolateProfileSample(profA, fMm, fStop, 1.0);

  const keyB = lensProfileBSel.value;
  const morph = Number(document.getElementById("lens-morph").value) / 100;
  if (keyB && lensProfiles.has(keyB) && morph > 0) {
    const profB = lensProfiles.get(keyB);
    const sb = interpolateProfileSample(
      profB,
      profB.metadata?.min_focal_mm || fMm,
      profB.metadata?.min_aperture_f || fStop,
      1.0
    );
    sample = blendLensSamples(sample, sb, morph);
  }

  lensRenderer.render(sample, profA.metadata, {
    mode: document.getElementById("lens-mode").value,
    isolate: document.getElementById("lens-isolate").value,
    differenceView: document.getElementById("lens-diff").checked,
    differenceGain: Number(document.getElementById("lens-diff-gain").value),
    distortion: Number(document.getElementById("lens-dist").value) / 100,
    ca: Number(document.getElementById("lens-ca").value) / 100,
    vignette: Number(document.getElementById("lens-vig").value) / 100,
    color: Number(document.getElementById("lens-color").value) / 100,
    halation: Number(document.getElementById("lens-hal").value) / 100,
    swirl: Number(document.getElementById("lens-swirl").value) / 100,
  });

  const dt = Math.max(0.1, performance.now() - t0).toFixed(1);
  lensPerf.textContent = `WEBGL2 · ${dt}ms`;
}

const lensSliders = [
  ["lens-morph", "val-morph"],
  ["lens-dist", "val-dist"],
  ["lens-ca", "val-ca"],
  ["lens-vig", "val-vig"],
  ["lens-color", "val-color"],
  ["lens-hal", "val-hal"],
  ["lens-swirl", "val-swirl"],
];

for (const [id, valId] of lensSliders) {
  const el = document.getElementById(id);
  const valEl = document.getElementById(valId);
  el.addEventListener("input", () => {
    valEl.textContent = `${el.value}%`;
    renderWebGLLens();
  });
}

for (const id of ["lens-profile-a", "lens-profile-b", "lens-mode", "lens-isolate", "lens-diff", "lens-diff-gain"]) {
  document.getElementById(id).addEventListener("change", renderWebGLLens);
}

document.getElementById("lens-img-input").addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  const bmp = await createImageBitmap(f);
  lensRenderer.setImage(bmp);
  bmp.close();
  renderWebGLLens();
});

document.getElementById("lens-demo-btn").addEventListener("click", () => {
  lensRenderer.setImage(makeDemoGridCanvas(960, 640, 0));
  renderWebGLLens();
});

document.getElementById("lens-json-input").addEventListener("change", async (e) => {
  const f = e.target.files?.[0];
  if (!f) return;
  try {
    const text = await f.text();
    const parsed = JSON.parse(text);
    lensProfiles.set(f.name, parsed);
    refreshLensSelectors();
    lensProfileASel.value = f.name;
    renderWebGLLens();
    // Also register in Pyodide worker so Compositor's Lens Emulation mode sees it
    if (compState.workerReady) {
      worker.postMessage({ type: "add_lens_profile", filename: f.name, content: text });
    }
  } catch (err) {
    alert(`Invalid .vplens.json file: ${err}`);
  }
});

document.getElementById("lens-reset-btn").addEventListener("click", () => {
  const defaults = {
    "lens-morph": 0,
    "lens-dist": 100,
    "lens-ca": 100,
    "lens-vig": 100,
    "lens-color": 100,
    "lens-hal": 0,
    "lens-swirl": 0,
  };
  for (const [id, v] of Object.entries(defaults)) {
    const el = document.getElementById(id);
    el.value = String(v);
    el.dispatchEvent(new Event("input"));
  }
  document.getElementById("lens-mode").value = "emulate";
  document.getElementById("lens-isolate").value = "all";
  document.getElementById("lens-diff").checked = false;
  renderWebGLLens();
});

document.getElementById("lens-export-btn").addEventListener("click", () => {
  downloadCanvasPng(lensCanvas, "vaporwave_lens_lab.png");
});

loadBundledLensProfiles();

/* ======================================================================
   WORKSPACE 3: 4-SHOT STACK & RAW GUARDRAIL
   ====================================================================== */
const stackFilesInput = document.getElementById("stack-files-input");
const stackFileList = document.getElementById("stack-file-list");
const stackWarnings = document.getElementById("stack-warnings");
const stackRunBtn = document.getElementById("stack-run-btn");
const stackExportBtn = document.getElementById("stack-export-btn");
const stackCanvas = document.getElementById("stack-canvas");
const stackOverlay = document.getElementById("stack-overlay");
const stackPerf = document.getElementById("stack-perf");
const stackLoader = document.getElementById("stack-loader");

let selectedStackFiles = [];

document.getElementById("stack-motion").addEventListener("input", (e) => {
  document.getElementById("val-stack-motion").textContent = `${e.target.value}%`;
});
document.getElementById("stack-ev").addEventListener("input", (e) => {
  document.getElementById("val-stack-ev").textContent = (Number(e.target.value) / 10).toFixed(1);
});

stackFilesInput.addEventListener("change", () => {
  const report = inspectPixelShiftFiles(stackFilesInput.files);
  selectedStackFiles = report.files;
  stackFileList.innerHTML = "";
  for (const f of report.files) {
    const li = document.createElement("li");
    li.textContent = `${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} MB)`;
    stackFileList.appendChild(li);
  }
  if (report.warnings.length) {
    stackWarnings.innerHTML = report.warnings.map((w) => `<p>${w}</p>`).join("");
    stackWarnings.hidden = false;
  } else {
    stackWarnings.hidden = true;
  }
  stackRunBtn.disabled = !report.canRunInBrowser;
});

stackRunBtn.addEventListener("click", async () => {
  if (!compState.workerReady) {
    alert("Wait a moment for Pyodide OpenCV WASM to finish loading.");
    return;
  }
  if (selectedStackFiles.length !== 4) return;
  stackRunBtn.disabled = true;
  stackLoader.hidden = false;
  stackPerf.textContent = "Aligning & stacking...";
  const maxDim = /Android|iPhone|iPad/i.test(navigator.userAgent) ? 1400 : 2400;
  const frames = [];
  const transfer = [];
  for (const f of selectedStackFiles) {
    const decoded = await decodeImageToRGBA(f, maxDim);
    frames.push(decoded);
    transfer.push(decoded.buffer);
  }
  worker.postMessage(
    {
      type: "stack4",
      id: ++compState.reqId,
      frames,
      motionSensitivity: Number(document.getElementById("stack-motion").value) / 100,
      exposureEv: Number(document.getElementById("stack-ev").value) / 10,
    },
    transfer
  );
});

stackExportBtn.addEventListener("click", () => {
  downloadCanvasPng(stackCanvas, "vaporwave_4shot_stack.png");
});
