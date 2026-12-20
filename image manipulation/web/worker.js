/* Vaporwave Pyodide (Python + NumPy + OpenCV WASM) Web Worker */

const PYODIDE_INDEX_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.4/full/";

let pyodide = null;
let ready = false;

function postStatus(message, progress = null) {
  self.postMessage({ type: "status", message, progress });
}

async function initEngine() {
  if (ready) return;
  try {
    postStatus("Downloading Pyodide WASM runtime...", 10);
    importScripts(`${PYODIDE_INDEX_URL}pyodide.js`);
    pyodide = await loadPyodide({ indexURL: PYODIDE_INDEX_URL });

    postStatus("Loading NumPy & OpenCV-Python (WASM)...", 35);
    await pyodide.loadPackage(["numpy", "opencv-python"]);

    postStatus("Fetching Vaporwave Python modes & lens profiles...", 70);
    const manifestRes = await fetch("./py/manifest.json");
    if (!manifestRes.ok) {
      throw new Error(`Failed to fetch ./py/manifest.json (HTTP ${manifestRes.status})`);
    }
    const manifest = await manifestRes.json();

    const fs = pyodide.FS;
    const ensureDir = (dirPath) => {
      const parts = dirPath.split("/").filter(Boolean);
      let cur = "";
      for (const p of parts) {
        cur += "/" + p;
        try {
          fs.mkdir(cur);
        } catch (_) {
          // already exists
        }
      }
    };

    ensureDir("/vaporwave/modes");
    ensureDir("/vaporwave/core/lens");
    ensureDir("/vaporwave/lens_profiles");

    const allFiles = [
      ...manifest.core_files,
      ...manifest.modes,
      ...manifest.lens_profiles,
    ];

    await Promise.all(
      allFiles.map(async (relPath) => {
        const res = await fetch(`./py/${relPath}`);
        if (!res.ok) return;
        const text = await res.text();
        const fullPath = `/vaporwave/${relPath}`;
        const parent = fullPath.substring(0, fullPath.lastIndexOf("/"));
        ensureDir(parent);
        fs.writeFile(fullPath, text, { encoding: "utf8" });
      })
    );

    // Ensure __init__.py exists in modes/
    try {
      fs.writeFile("/vaporwave/modes/__init__.py", "", { encoding: "utf8" });
    } catch (_) {}

    postStatus("Initializing Python mode registry...", 90);
    const modesJson = pyodide.runPython(`
import sys, json, importlib.util
from pathlib import Path

if "/vaporwave" not in sys.path:
    sys.path.insert(0, "/vaporwave")

import cv2
import numpy as np
from utils import align_images
from core.pipeline import adjust_channel_tone, transform_channel
from core.patchbay import (
    SIGNAL_COLORS,
    PatchGraph,
    build_module_registry,
    create_starter_patch,
)

_LOADED_MODES = {}
_PATCH_REGISTRY = None
_PATCH_GRAPH = None

def load_all_modes():
    _LOADED_MODES.clear()
    modes_dir = Path("/vaporwave/modes")
    out = []
    for f in sorted(modes_dir.glob("*.py")):
        if f.name == "__init__.py":
            continue
        mod_name = f"modes.{f.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            if hasattr(mod, "NAME") and hasattr(mod, "REQUIRED_CHANNELS") and hasattr(mod, "PARAMETERS") and hasattr(mod, "process"):
                if hasattr(mod, "refresh_parameters"):
                    mod.refresh_parameters()
                _LOADED_MODES[mod.NAME] = mod
                params_serialized = []
                for p in mod.PARAMETERS:
                    params_serialized.append({
                        "name": p[0],
                        "type": p[1],
                        "spec": list(p[2]) if isinstance(p[2], tuple) else p[2],
                        "help": p[3] if len(p) > 3 else "",
                    })
                out.append({
                    "name": mod.NAME,
                    "req_channels": list(mod.REQUIRED_CHANNELS),
                    "params": params_serialized,
                })
        except Exception as e:
            print(f"[Vaporwave Worker] Skipping {f.name}: {e}")
    out.sort(key=lambda x: x["name"])
    return out

def _rgba_to_bgr(buf_bytes, width, height):
    if hasattr(buf_bytes, "to_py"):
        buf_bytes = buf_bytes.to_py()
    arr = np.frombuffer(buf_bytes, dtype=np.uint8).reshape((height, width, 4))
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)

def _bgr_to_rgba_bytes(bgr):
    if bgr.ndim == 2:
        rgba = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGBA)
    elif bgr.shape[2] == 4:
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGRA2RGBA)
    else:
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
    return rgba.shape[1], rgba.shape[0], np.ascontiguousarray(rgba).tobytes()

def run_mode(mode_name, channel_buffers, transforms, params):
    mod = _LOADED_MODES[mode_name]
    imgs = {}
    for ch, info in channel_buffers.items():
        if info is None:
            imgs[ch] = None
            continue
        bgr = _rgba_to_bgr(info["bytes"], int(info["width"]), int(info["height"]))
        tr = transforms.get(ch, {})
        bgr = adjust_channel_tone(
            bgr,
            exposure_ev=float(tr.get("ev", 0.0)),
            wb_temp=float(tr.get("temp", 0.0)),
            wb_tint=float(tr.get("tint", 0.0)),
            contrast=float(tr.get("contrast", 1.0)),
            saturation=float(tr.get("sat", 1.0)),
        )
        bgr = transform_channel(
            bgr,
            x_off=float(tr.get("x", 0.0)),
            y_off=float(tr.get("y", 0.0)),
            rot=float(tr.get("rot", 0.0)),
            fill_mode=str(tr.get("fill", "Black")),
        )
        imgs[ch] = bgr

    req = list(mod.REQUIRED_CHANNELS)
    imgs_to_use = []
    kwargs = {}

    if req == ["dynamic"]:
        for p in mod.PARAMETERS:
            pname, ptype = p[0], p[1]
            if ptype == "source":
                ch = str(params.get(pname, p[2]))
                if imgs.get(ch) is None:
                    raise ValueError(f"Missing image in channel {ch}")
                imgs_to_use.append(imgs[ch])
            elif pname in params:
                kwargs[pname] = params[pname]
    else:
        for ch in req:
            if imgs.get(ch) is None:
                raise ValueError(f"Missing image in channel {ch}")
            imgs_to_use.append(imgs[ch])
        for p in mod.PARAMETERS:
            pname = p[0]
            if pname in params and not pname.endswith("_source"):
                kwargs[pname] = params[pname]

    if len(imgs_to_use) == 3:
        imgs_to_use = list(align_images(imgs_to_use[0], imgs_to_use[1], imgs_to_use[2]))
    elif len(imgs_to_use) == 2:
        h1, w1 = imgs_to_use[0].shape[:2]
        h2, w2 = imgs_to_use[1].shape[:2]
        mh, mw = min(h1, h2), min(w1, w2)
        def _crop(im):
            h, w = im.shape[:2]
            sy, sx = h // 2 - mh // 2, w // 2 - mw // 2
            return im[sy:sy+mh, sx:sx+mw]
        imgs_to_use = [_crop(imgs_to_use[0]), _crop(imgs_to_use[1])]

    res = mod.process(*imgs_to_use, **kwargs)
    if isinstance(res, tuple):
        res = res[-1]
    return _bgr_to_rgba_bytes(res)

def stack_4_images(frames_list, motion_sens=0.35, exposure_ev=0.0):
    floats = []
    h0, w0 = int(frames_list[0]["height"]), int(frames_list[0]["width"])
    for item in frames_list:
        arr = np.frombuffer(item["bytes"], dtype=np.uint8).reshape((int(item["height"]), int(item["width"]), 4))
        rgb = arr[:, :, :3].astype(np.float32) / 255.0
        if rgb.shape[:2] != (h0, w0):
            rgb = cv2.resize(rgb, (w0, h0), interpolation=cv2.INTER_CUBIC)
        floats.append(rgb)

    ref_gray = cv2.cvtColor(floats[0], cv2.COLOR_RGB2GRAY)
    hann = cv2.createHanningWindow((w0, h0), cv2.CV_32F)
    aligned = [floats[0]]
    shifts = [[0.0, 0.0]]
    for k in range(1, len(floats)):
        gk = cv2.cvtColor(floats[k], cv2.COLOR_RGB2GRAY)
        (dx, dy), _ = cv2.phaseCorrelate(gk, ref_gray, hann)
        shifts.append([round(float(dx), 2), round(float(dy), 2)])
        M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        warped = cv2.warpAffine(floats[k], M, (w0, h0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)
        aligned.append(warped)

    stack = np.stack(aligned, axis=0)
    mean_img = np.mean(stack, axis=0)
    sens = float(motion_sens)
    if sens > 0.0:
        spread = np.max(stack, axis=0) - np.min(stack, axis=0)
        score = np.max(spread, axis=-1)
        thresh = 0.25 * (1.0 - 0.90 * min(max(sens, 0.0), 1.0)) ** 1.35
        binary = (score > thresh).astype(np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        dilated = cv2.dilate(cleaned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        mask = np.clip(cv2.GaussianBlur(dilated.astype(np.float32), (0, 0), sigmaX=2.0), 0.0, 1.0)
        out = (1.0 - mask[..., None]) * mean_img + mask[..., None] * floats[0]
    else:
        out = mean_img

    if abs(float(exposure_ev)) > 1e-4:
        out = out * (2.0 ** float(exposure_ev))
    out_u8 = np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    rgba = np.concatenate([out_u8, np.full((h0, w0, 1), 255, dtype=np.uint8)], axis=-1)
    return w0, h0, np.ascontiguousarray(rgba).tobytes(), shifts

def _serialize_patch_catalog():
    global _PATCH_REGISTRY, _PATCH_GRAPH
    _PATCH_REGISTRY = build_module_registry()
    if _PATCH_GRAPH is None:
        _PATCH_GRAPH = create_starter_patch("Mask-Driven Crossfade", registry=_PATCH_REGISTRY)
    else:
        _PATCH_GRAPH.registry = _PATCH_REGISTRY
    specs = []
    for spec in _PATCH_REGISTRY.values():
        specs.append({
            "type_id": spec.type_id,
            "name": spec.name,
            "category": spec.category,
            "inputs": [{"name": p.name, "label": p.label, "signal_type": p.signal_type, "required": p.required} for p in spec.inputs],
            "outputs": [{"name": p.name, "label": p.label, "signal_type": p.signal_type} for p in spec.outputs],
            "parameters": [
                {
                    "name": p[0],
                    "type": p[1],
                    "spec": list(p[2]) if isinstance(p[2], tuple) else p[2],
                    "help": p[3] if len(p) > 3 else "",
                }
                for p in spec.parameters
            ],
        })
    return {
        "signal_colors": dict(SIGNAL_COLORS),
        "modules": specs,
        "graph": _PATCH_GRAPH.to_dict(),
    }

def patch_load_preset(preset_name):
    global _PATCH_GRAPH
    if preset_name == "Blank":
        _PATCH_GRAPH = PatchGraph(registry=_PATCH_REGISTRY)
        src = _PATCH_GRAPH.add_node("builtin:source", x=-320, y=0, label="SRC A")
        crt = _PATCH_GRAPH.add_node("builtin:crt", x=40, y=-30)
        out = _PATCH_GRAPH.add_node("builtin:master_out", x=360, y=0)
        _PATCH_GRAPH.connect(src.node_id, "OUT", crt.node_id, "IN")
        _PATCH_GRAPH.connect(crt.node_id, "THRU", out.node_id, "IN")
    else:
        _PATCH_GRAPH = create_starter_patch(preset_name, registry=_PATCH_REGISTRY)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_load_json_str(json_str):
    global _PATCH_GRAPH
    data = json.loads(json_str)
    _PATCH_GRAPH = PatchGraph.from_dict(data, registry=_PATCH_REGISTRY)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_add_node(type_id, x, y):
    n = _PATCH_GRAPH.add_node(type_id, x=float(x), y=float(y))
    return json.dumps({"node_id": n.node_id, "graph": _PATCH_GRAPH.to_dict()})

def patch_remove_node(node_id):
    _PATCH_GRAPH.remove_node(node_id)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_move_node(node_id, x, y):
    if node_id in _PATCH_GRAPH.nodes:
        _PATCH_GRAPH.nodes[node_id].x = float(x)
        _PATCH_GRAPH.nodes[node_id].y = float(y)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_set_param(node_id, param_name, val):
    _PATCH_GRAPH.set_param(node_id, param_name, val)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_connect(src_node, src_port, dst_node, dst_port):
    _PATCH_GRAPH.connect(src_node, src_port, dst_node, dst_port)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_disconnect_input(dst_node, dst_port):
    _PATCH_GRAPH.disconnect_input(dst_node, dst_port)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_set_source_image(node_id, buf_bytes, width, height, label_path=""):
    bgr = _rgba_to_bgr(buf_bytes, int(width), int(height))
    _PATCH_GRAPH.set_source_image(node_id, bgr, path=label_path)
    return json.dumps(_PATCH_GRAPH.to_dict())

def patch_eval(max_dim=None, include_crts=True):
    crts = {}
    if include_crts:
        for nid, node in _PATCH_GRAPH.nodes.items():
            if node.type_id == "builtin:crt":
                im = _PATCH_GRAPH.evaluate_crt(nid, scrubbing=False)
                if im is not None:
                    w, h, b = _bgr_to_rgba_bytes(im)
                    crts[nid] = (w, h, b)
    master = None
    m_im = _PATCH_GRAPH.evaluate_master(max_dim=None if max_dim in (None, 0) else int(max_dim))
    if m_im is not None:
        master = _bgr_to_rgba_bytes(m_im)
    return crts, master, dict(_PATCH_GRAPH.node_status), dict(_PATCH_GRAPH.node_errors)

json.dumps({
    "modes": load_all_modes(),
    "patchbay": _serialize_patch_catalog(),
})
`);

    ready = true;
    const initPayload = JSON.parse(modesJson);
    postStatus(`Python WASM Ready (${initPayload.modes.length} modes + Patchbay)`, 100);
    self.postMessage({ type: "ready", modes: initPayload.modes, patchbay: initPayload.patchbay });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type === "init") {
    await initEngine();
    return;
  }

  if (!ready || !pyodide) {
    self.postMessage({ type: "error", id: msg.id, message: "Pyodide engine is still initializing." });
    return;
  }

  if (msg.type === "add_lens_profile") {
    try {
      const safeName = msg.filename.endsWith(".vplens.json") ? msg.filename : `${msg.filename}.vplens.json`;
      pyodide.FS.writeFile(`/vaporwave/lens_profiles/${safeName}`, msg.content, { encoding: "utf8" });
      const modesJson = pyodide.runPython("json.dumps(load_all_modes())");
      self.postMessage({ type: "modes_updated", modes: JSON.parse(modesJson), filename: safeName });
    } catch (err) {
      self.postMessage({ type: "error", id: msg.id, message: String(err) });
    }
    return;
  }

  if (msg.type === "process") {
    try {
      const t0 = performance.now();
      const chMap = {};
      for (const ch of ["R", "G", "B"]) {
        const entry = msg.channels[ch];
        chMap[ch] = entry
          ? { bytes: new Uint8Array(entry.buffer), width: entry.width, height: entry.height }
          : null;
      }

      const pyRun = pyodide.globals.get("run_mode");
      const pyCh = pyodide.toPy(chMap);
      const pyTr = pyodide.toPy(msg.transforms || {});
      const pyParams = pyodide.toPy(msg.params || {});

      const resultProxy = pyRun(msg.modeName, pyCh, pyTr, pyParams);
      const [outW, outH, rawBytes] = resultProxy.toJs();

      pyCh.destroy();
      pyTr.destroy();
      pyParams.destroy();
      resultProxy.destroy();

      const copy = new Uint8Array(rawBytes);
      const elapsedMs = Math.round(performance.now() - t0);
      self.postMessage(
        {
          type: "result",
          id: msg.id,
          isExport: Boolean(msg.isExport),
          width: outW,
          height: outH,
          buffer: copy.buffer,
          elapsedMs,
        },
        [copy.buffer]
      );
    } catch (err) {
      self.postMessage({ type: "error", id: msg.id, message: String(err) });
    }
    return;
  }

  if (msg.type === "stack4") {
    try {
      const t0 = performance.now();
      const frames = msg.frames.map((f) => ({
        bytes: new Uint8Array(f.buffer),
        width: f.width,
        height: f.height,
      }));
      const pyStack = pyodide.globals.get("stack_4_images");
      const pyFrames = pyodide.toPy(frames);
      const resProxy = pyStack(pyFrames, msg.motionSensitivity ?? 0.35, msg.exposureEv ?? 0.0);
      const [outW, outH, rawBytes, shifts] = resProxy.toJs();
      pyFrames.destroy();
      resProxy.destroy();

      const copy = new Uint8Array(rawBytes);
      const elapsedMs = Math.round(performance.now() - t0);
      self.postMessage(
        {
          type: "stack4_result",
          id: msg.id,
          width: outW,
          height: outH,
          buffer: copy.buffer,
          shifts,
          elapsedMs,
        },
        [copy.buffer]
      );
    } catch (err) {
      self.postMessage({ type: "error", id: msg.id, message: String(err) });
    }
    return;
  }

  /* ---------------- Eurorack Patchbay RPC ---------------- */
  if (msg.type.startsWith("patch_")) {
    try {
      if (msg.type === "patch_load_preset") {
        const gJson = pyodide.globals.get("patch_load_preset")(msg.preset);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson) });
      } else if (msg.type === "patch_load_json") {
        const gJson = pyodide.globals.get("patch_load_json_str")(msg.json);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson) });
      } else if (msg.type === "patch_add_node") {
        const res = JSON.parse(pyodide.globals.get("patch_add_node")(msg.typeId, msg.x, msg.y));
        self.postMessage({ type: "patch_graph", graph: res.graph, selectedNodeId: res.node_id });
      } else if (msg.type === "patch_remove_node") {
        const gJson = pyodide.globals.get("patch_remove_node")(msg.nodeId);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson) });
      } else if (msg.type === "patch_move_node") {
        const gJson = pyodide.globals.get("patch_move_node")(msg.nodeId, msg.x, msg.y);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson), silent: true });
      } else if (msg.type === "patch_set_param") {
        const gJson = pyodide.globals.get("patch_set_param")(msg.nodeId, msg.paramName, msg.value);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson), silent: true });
      } else if (msg.type === "patch_connect") {
        const gJson = pyodide.globals.get("patch_connect")(msg.srcNode, msg.srcPort, msg.dstNode, msg.dstPort);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson) });
      } else if (msg.type === "patch_disconnect_input") {
        const gJson = pyodide.globals.get("patch_disconnect_input")(msg.dstNode, msg.dstPort);
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson) });
      } else if (msg.type === "patch_set_source_image") {
        const gJson = pyodide.globals.get("patch_set_source_image")(
          msg.nodeId,
          new Uint8Array(msg.buffer),
          msg.width,
          msg.height,
          msg.labelPath || ""
        );
        self.postMessage({ type: "patch_graph", graph: JSON.parse(gJson) });
      } else if (msg.type === "patch_eval") {
        const t0 = performance.now();
        const resProxy = pyodide.globals.get("patch_eval")(
          msg.maxDim ?? 640,
          Boolean(msg.includeCrts ?? true)
        );
        const [crtsMap, masterTuple, statusMap, errMap] = resProxy.toJs({ dict_converter: Object.fromEntries });
        resProxy.destroy();

        const transfer = [];
        const crtsOut = {};
        for (const [nid, tuple] of Object.entries(crtsMap || {})) {
          const [w, h, rawBytes] = tuple;
          const copy = new Uint8Array(rawBytes);
          crtsOut[nid] = { width: w, height: h, buffer: copy.buffer };
          transfer.push(copy.buffer);
        }
        let masterOut = null;
        if (masterTuple) {
          const [w, h, rawBytes] = masterTuple;
          const copy = new Uint8Array(rawBytes);
          masterOut = { width: w, height: h, buffer: copy.buffer };
          transfer.push(copy.buffer);
        }
        const elapsedMs = Math.round(performance.now() - t0);
        self.postMessage(
          {
            type: "patch_eval_result",
            id: msg.id,
            isExport: Boolean(msg.isExport),
            crts: crtsOut,
            master: masterOut,
            nodeStatus: statusMap || {},
            nodeErrors: errMap || {},
            elapsedMs,
          },
          transfer
        );
      }
    } catch (err) {
      self.postMessage({ type: "patch_error", id: msg.id, message: String(err) });
    }
  }
};
