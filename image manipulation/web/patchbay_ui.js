/* Interactive 2D Eurorack Patchbay UI powered by core/patchbay.py in Pyodide WASM */

export function createPatchbayController({ worker, makeDemoGridCanvas, downloadCanvasPng }) {
  const paletteEl = document.getElementById("pb-palette");
  const searchEl = document.getElementById("pb-search");
  const presetSel = document.getElementById("pb-preset");
  const stageEl = document.getElementById("pb-stage");
  const worldEl = document.getElementById("pb-world");
  const cablesSvg = document.getElementById("pb-cables");
  const nodesLayer = document.getElementById("pb-nodes");
  const loaderEl = document.getElementById("pb-loader");
  const loaderTextEl = document.getElementById("pb-loader-text");
  const statusEl = document.getElementById("pb-status");
  const inspectorTitleEl = document.getElementById("pb-insp-title");
  const inspectorFormEl = document.getElementById("pb-insp-form");
  const masterCanvas = document.getElementById("pb-master-canvas");
  const masterCtx = masterCanvas.getContext("2d");

  const state = {
    ready: false,
    signalColors: {},
    catalog: new Map(), // type_id -> spec
    graph: { nodes: [], edges: [] },
    selectedNodeId: null,
    nodeStatus: {},
    nodeErrors: {},
    crtCanvases: new Map(), // node_id -> canvas
    // Pan / zoom of the 2D rack world
    panX: 460,
    panY: 240,
    zoom: 0.9,
    // Pending patch cable (click output -> click input)
    pendingSrc: null, // { nodeId, portName, color }
    evalId: 0,
    evalTimer: null,
  };

  function setLoading(active, msg = "Evaluating patchbay...") {
    loaderEl.hidden = !active;
    if (active) loaderTextEl.textContent = msg;
  }

  function applyWorldTransform() {
    worldEl.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  }

  function fitView() {
    if (!state.graph.nodes.length) {
      state.panX = stageEl.clientWidth / 2 || 420;
      state.panY = stageEl.clientHeight / 2 || 240;
      state.zoom = 0.9;
      applyWorldTransform();
      return;
    }
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (const n of state.graph.nodes) {
      minX = Math.min(minX, n.x);
      minY = Math.min(minY, n.y);
      maxX = Math.max(maxX, n.x + 210);
      maxY = Math.max(maxY, n.y + 180);
    }
    const gw = Math.max(300, maxX - minX + 120);
    const gh = Math.max(220, maxY - minY + 120);
    const sw = Math.max(320, stageEl.clientWidth || 720);
    const sh = Math.max(240, stageEl.clientHeight || 480);
    state.zoom = Math.max(0.35, Math.min(1.15, Math.min(sw / gw, sh / gh)));
    state.panX = sw / 2 - ((minX + maxX) / 2) * state.zoom;
    state.panY = sh / 2 - ((minY + maxY) / 2) * state.zoom;
    applyWorldTransform();
  }

  // Stage pan & zoom
  let panning = false;
  let panStart = { x: 0, y: 0, px: 0, py: 0 };

  stageEl.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = stageEl.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
      const nextZoom = Math.max(0.25, Math.min(2.2, state.zoom * factor));
      state.panX = mx - ((mx - state.panX) * nextZoom) / state.zoom;
      state.panY = my - ((my - state.panY) * nextZoom) / state.zoom;
      state.zoom = nextZoom;
      applyWorldTransform();
    },
    { passive: false }
  );

  stageEl.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".pb-node") || e.target.closest(".stage-toolbar")) return;
    if (state.pendingSrc) {
      state.pendingSrc = null;
      statusEl.textContent = "Patch cancelled";
      renderCables();
    }
    panning = true;
    panStart = { x: e.clientX, y: e.clientY, px: state.panX, py: state.panY };
    stageEl.setPointerCapture(e.pointerId);
  });

  stageEl.addEventListener("pointermove", (e) => {
    if (!panning) return;
    state.panX = panStart.px + (e.clientX - panStart.x);
    state.panY = panStart.py + (e.clientY - panStart.y);
    applyWorldTransform();
  });

  const endPan = () => { panning = false; };
  stageEl.addEventListener("pointerup", endPan);
  stageEl.addEventListener("pointercancel", endPan);

  function renderPalette() {
    const q = searchEl.value.trim().toLowerCase();
    paletteEl.innerHTML = "";
    const order = ["I/O", "Utility", "Mode"];
    const grouped = { "I/O": [], Utility: [], Mode: [] };

    for (const spec of state.catalog.values()) {
      if (q && !spec.name.toLowerCase().includes(q) && !spec.category.toLowerCase().includes(q)) continue;
      (grouped[spec.category] || grouped.Mode).push(spec);
    }

    for (const cat of order) {
      const items = grouped[cat];
      if (!items.length) continue;
      const hdr = document.createElement("div");
      hdr.className = "pb-cat-hdr";
      hdr.textContent = cat.toUpperCase();
      paletteEl.appendChild(hdr);

      for (const spec of items) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pb-mod-btn";
        btn.textContent = `+ ${spec.name}`;
        btn.addEventListener("click", () => {
          const cx = ((stageEl.clientWidth / 2 - state.panX) / state.zoom) - 90 + (Math.random() * 60 - 30);
          const cy = ((stageEl.clientHeight / 2 - state.panY) / state.zoom) - 60 + (Math.random() * 60 - 30);
          worker.postMessage({ type: "patch_add_node", typeId: spec.type_id, x: cx, y: cy });
        });
        paletteEl.appendChild(btn);
      }
    }
  }

  searchEl.addEventListener("input", renderPalette);

  function scheduleEval(delayMs = 100) {
    if (!state.ready) return;
    clearTimeout(state.evalTimer);
    state.evalTimer = setTimeout(() => runEval(false), delayMs);
  }

  function runEval(isExport = false) {
    if (!state.ready) return;
    const id = ++state.evalId;
    setLoading(true, isExport ? "Rendering Master Out (Full-Res)..." : "Evaluating Eurorack patch...");
    worker.postMessage({
      type: "patch_eval",
      id,
      isExport,
      maxDim: isExport ? 0 : 540,
      includeCrts: !isExport,
    });
  }

  function getJackCenter(nodeId, dir, portName) {
    const el = nodesLayer.querySelector(
      `.pb-jack[data-node="${nodeId}"][data-dir="${dir}"][data-port="${portName}"]`
    );
    if (!el) return null;
    const nodeEl = el.closest(".pb-node");
    const nRect = nodeEl.getBoundingClientRect();
    const jRect = el.getBoundingClientRect();
    const node = state.graph.nodes.find((n) => n.node_id === nodeId);
    if (!node) return null;
    return {
      x: node.x + (jRect.left - nRect.left + jRect.width / 2) / state.zoom,
      y: node.y + (jRect.top - nRect.top + jRect.height / 2) / state.zoom,
    };
  }

  function renderCables() {
    cablesSvg.innerHTML = "";
    for (const edge of state.graph.edges) {
      const p1 = getJackCenter(edge.src_node, "out", edge.src_port);
      const p2 = getJackCenter(edge.dst_node, "in", edge.dst_port);
      if (!p1 || !p2) continue;

      const srcNode = state.graph.nodes.find((n) => n.node_id === edge.src_node);
      const spec = srcNode ? state.catalog.get(srcNode.type_id) : null;
      const portSpec = spec?.outputs.find((o) => o.name === edge.src_port);
      const color = state.signalColors[portSpec?.signal_type || "rgb"] || "#00ffff";

      const dx = Math.abs(p2.x - p1.x);
      const droop = Math.min(110, 28 + dx * 0.18);
      const c1x = p1.x + Math.max(45, dx * 0.35);
      const c1y = p1.y + droop;
      const c2x = p2.x - Math.max(45, dx * 0.35);
      const c2y = p2.y + droop;

      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", `M ${p1.x} ${p1.y} C ${c1x} ${c1y}, ${c2x} ${c2y}, ${p2.x} ${p2.y}`);
      path.setAttribute("stroke", color);
      path.setAttribute("class", "pb-cable");
      path.addEventListener("click", (e) => {
        e.stopPropagation();
        worker.postMessage({
          type: "patch_disconnect_input",
          dstNode: edge.dst_node,
          dstPort: edge.dst_port,
        });
      });
      cablesSvg.appendChild(path);
    }
  }

  function renderNodes() {
    nodesLayer.innerHTML = "";
    state.crtCanvases.clear();

    for (const node of state.graph.nodes) {
      const spec = state.catalog.get(node.type_id);
      if (!spec) continue;

      const card = document.createElement("div");
      card.className = "pb-node" + (state.selectedNodeId === node.node_id ? " selected" : "");
      card.dataset.nodeId = node.node_id;
      card.style.left = `${node.x}px`;
      card.style.top = `${node.y}px`;

      // Header (drag handle)
      const head = document.createElement("div");
      head.className = "pb-node-head";

      const led = document.createElement("span");
      const st = state.nodeStatus[node.node_id] || "idle";
      led.className = `pb-led led-${st}`;
      led.title = state.nodeErrors[node.node_id] || st;

      const title = document.createElement("span");
      title.className = "pb-node-title";
      title.textContent = node.label || spec.name;

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "pb-del-btn";
      delBtn.textContent = "×";
      delBtn.title = "Remove module";
      delBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (state.selectedNodeId === node.node_id) state.selectedNodeId = null;
        worker.postMessage({ type: "patch_remove_node", nodeId: node.node_id });
      });

      head.append(led, title, delBtn);
      card.appendChild(head);

      // Drag node by header
      head.addEventListener("pointerdown", (e) => {
        if (e.target === delBtn) return;
        e.stopPropagation();
        selectNode(node.node_id);
        const startX = e.clientX;
        const startY = e.clientY;
        const origX = node.x;
        const origY = node.y;
        head.setPointerCapture(e.pointerId);

        const onMove = (ev) => {
          node.x = Math.round(origX + (ev.clientX - startX) / state.zoom);
          node.y = Math.round(origY + (ev.clientY - startY) / state.zoom);
          card.style.left = `${node.x}px`;
          card.style.top = `${node.y}px`;
          renderCables();
        };
        const onUp = () => {
          head.removeEventListener("pointermove", onMove);
          head.removeEventListener("pointerup", onUp);
          worker.postMessage({ type: "patch_move_node", nodeId: node.node_id, x: node.x, y: node.y });
        };
        head.addEventListener("pointermove", onMove);
        head.addEventListener("pointerup", onUp);
      });

      card.addEventListener("click", (e) => {
        e.stopPropagation();
        selectNode(node.node_id);
      });

      // CRT screen embedded inside CRT Monitor nodes
      if (node.type_id === "builtin:crt") {
        const screenWrap = document.createElement("div");
        screenWrap.className = "pb-crt-screen" + (node.params.scanlines ? " scanlines" : "");
        const c = document.createElement("canvas");
        c.width = 160;
        c.height = 110;
        screenWrap.appendChild(c);
        card.appendChild(screenWrap);
        state.crtCanvases.set(node.node_id, c);
      }

      // Jacks body (Inputs left, Outputs right)
      const body = document.createElement("div");
      body.className = "pb-jacks-body";

      const inCol = document.createElement("div");
      inCol.className = "pb-jacks-col";
      for (const p of spec.inputs) {
        const row = document.createElement("div");
        row.className = "pb-jack-row";
        const jack = document.createElement("button");
        jack.type = "button";
        jack.className = "pb-jack";
        jack.dataset.node = node.node_id;
        jack.dataset.dir = "in";
        jack.dataset.port = p.name;
        const col = state.signalColors[p.signal_type] || "#00ffff";
        jack.style.borderColor = col;
        const isWired = state.graph.edges.some((ed) => ed.dst_node === node.node_id && ed.dst_port === p.name);
        if (isWired) jack.style.background = col;
        jack.title = isWired ? `${p.label} (click to unplug, or patch new wire)` : `${p.label} (input)`;

        jack.addEventListener("click", (e) => {
          e.stopPropagation();
          if (state.pendingSrc) {
            worker.postMessage({
              type: "patch_connect",
              srcNode: state.pendingSrc.nodeId,
              srcPort: state.pendingSrc.portName,
              dstNode: node.node_id,
              dstPort: p.name,
            });
            state.pendingSrc = null;
          } else if (isWired) {
            worker.postMessage({
              type: "patch_disconnect_input",
              dstNode: node.node_id,
              dstPort: p.name,
            });
          }
        });

        const lbl = document.createElement("span");
        lbl.textContent = p.label;
        row.append(jack, lbl);
        inCol.appendChild(row);
      }

      const outCol = document.createElement("div");
      outCol.className = "pb-jacks-col pb-jacks-out";
      for (const p of spec.outputs) {
        const row = document.createElement("div");
        row.className = "pb-jack-row";
        const lbl = document.createElement("span");
        lbl.textContent = p.label;

        const jack = document.createElement("button");
        jack.type = "button";
        jack.className = "pb-jack";
        jack.dataset.node = node.node_id;
        jack.dataset.dir = "out";
        jack.dataset.port = p.name;
        const col = state.signalColors[p.signal_type] || "#00ffff";
        jack.style.borderColor = col;
        if (state.pendingSrc?.nodeId === node.node_id && state.pendingSrc?.portName === p.name) {
          jack.classList.add("pending");
        }
        jack.title = `${p.label} (click to start patch cable)`;

        jack.addEventListener("click", (e) => {
          e.stopPropagation();
          state.pendingSrc = { nodeId: node.node_id, portName: p.name, color: col };
          statusEl.textContent = `Patching ${node.label || spec.name}.${p.label} → click an Input jack`;
          renderNodes();
        });

        row.append(lbl, jack);
        outCol.appendChild(row);
      }

      body.append(inCol, outCol);
      card.appendChild(body);
      nodesLayer.appendChild(card);
    }

    requestAnimationFrame(renderCables);
  }

  function selectNode(nodeId) {
    state.selectedNodeId = nodeId;
    nodesLayer.querySelectorAll(".pb-node").forEach((el) => {
      el.classList.toggle("selected", el.dataset.nodeId === nodeId);
    });
    renderInspector();
  }

  function sendImageToSourceNode(nodeId, canvas, labelPath = "demo_grid.png") {
    const data = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    const copy = new Uint8Array(data);
    worker.postMessage(
      {
        type: "patch_set_source_image",
        nodeId,
        width: canvas.width,
        height: canvas.height,
        buffer: copy.buffer,
        labelPath,
      },
      [copy.buffer]
    );
  }

  function renderInspector() {
    inspectorFormEl.innerHTML = "";
    const node = state.graph.nodes.find((n) => n.node_id === state.selectedNodeId);
    if (!node) {
      inspectorTitleEl.textContent = "MODULE INSPECTOR";
      inspectorFormEl.innerHTML = '<p class="muted small">Click any module on the rack to edit its parameters.</p>';
      return;
    }
    const spec = state.catalog.get(node.type_id);
    if (!spec) return;

    inspectorTitleEl.textContent = `${(node.label || spec.name).toUpperCase()}`;

    if (node.type_id === "builtin:source") {
      const btnRow = document.createElement("div");
      btnRow.className = "btn-row";

      const fileLbl = document.createElement("label");
      fileLbl.className = "btn-primary file-label-btn";
      fileLbl.textContent = "LOAD IMAGE";
      const fileInp = document.createElement("input");
      fileInp.type = "file";
      fileInp.accept = "image/*";
      fileInp.hidden = true;
      fileInp.addEventListener("change", async () => {
        const f = fileInp.files?.[0];
        if (!f) return;
        const bmp = await createImageBitmap(f);
        const c = document.createElement("canvas");
        c.width = bmp.width;
        c.height = bmp.height;
        c.getContext("2d").drawImage(bmp, 0, 0);
        bmp.close();
        sendImageToSourceNode(node.node_id, c, f.name);
      });
      fileLbl.appendChild(fileInp);

      const demoBtn = document.createElement("button");
      demoBtn.type = "button";
      demoBtn.className = "btn-secondary";
      demoBtn.textContent = "DEMO GRID";
      demoBtn.addEventListener("click", () => {
        sendImageToSourceNode(node.node_id, makeDemoGridCanvas(720, 480, 0), "demo_grid.png");
      });

      btnRow.append(fileLbl, demoBtn);
      inspectorFormEl.appendChild(btnRow);
      return;
    }

    if (!spec.parameters.length) {
      inspectorFormEl.innerHTML = '<p class="muted small">No parameters for this module.</p>';
      return;
    }

    for (const p of spec.parameters) {
      const wrap = document.createElement("div");
      wrap.className = "tr-row";
      const curVal = node.params[p.name];

      if (p.type === "combo") {
        const lbl = document.createElement("label");
        lbl.textContent = p.name;
        lbl.title = p.help || "";
        const sel = document.createElement("select");
        for (const opt of p.spec) sel.add(new Option(String(opt), String(opt)));
        sel.value = String(curVal ?? p.spec[0]);
        sel.addEventListener("change", () => {
          const v = /^\d+$/.test(sel.value) ? Number(sel.value) : sel.value;
          node.params[p.name] = v;
          worker.postMessage({ type: "patch_set_param", nodeId: node.node_id, paramName: p.name, value: v });
          scheduleEval(80);
        });
        wrap.append(lbl, sel);
      } else if (p.type === "spin" || p.type === "float_slider") {
        const isFloat = p.type === "float_slider";
        const min = Number(p.spec[0]);
        const max = Number(p.spec[1]);
        const step = isFloat ? 0.01 : 1;
        const val = Number(curVal ?? p.spec[2]);

        const head = document.createElement("div");
        head.className = "tr-head";
        const lbl = document.createElement("label");
        lbl.textContent = p.name;
        lbl.title = p.help || "";
        const num = document.createElement("input");
        num.type = "number";
        num.className = "tr-num";
        num.min = String(min);
        num.max = String(max);
        num.step = String(step);
        num.value = String(val);
        head.append(lbl, num);

        const sl = document.createElement("input");
        sl.type = "range";
        sl.className = "tr-slider";
        sl.min = String(min);
        sl.max = String(max);
        sl.step = String(step);
        sl.value = String(val);

        const updateVal = (raw, srcEl = null) => {
          const clamped = Math.max(min, Math.min(max, raw));
          const finalV = isFloat ? Math.round(clamped * 100) / 100 : Math.round(clamped);
          node.params[p.name] = finalV;
          if (srcEl !== num) num.value = String(finalV);
          if (srcEl !== sl) sl.value = String(finalV);
          worker.postMessage({ type: "patch_set_param", nodeId: node.node_id, paramName: p.name, value: finalV });
          scheduleEval(90);
        };

        sl.addEventListener("input", () => updateVal(Number(sl.value), sl));
        num.addEventListener("input", () => {
          const parsed = parseFloat(num.value);
          if (!Number.isNaN(parsed)) updateVal(parsed, num);
        });
        wrap.addEventListener(
          "wheel",
          (e) => {
            e.preventDefault();
            const dir = e.deltaY < 0 ? 1 : -1;
            const dStep = isFloat ? (e.shiftKey ? 0.01 : 0.1) : (e.shiftKey ? 5 : 1);
            updateVal(Number(node.params[p.name] ?? val) + dir * dStep);
          },
          { passive: false }
        );

        wrap.append(head, sl);
      } else if (p.type === "check") {
        const lbl = document.createElement("label");
        lbl.className = "check-label";
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = Boolean(curVal ?? p.spec);
        chk.addEventListener("change", () => {
          node.params[p.name] = chk.checked;
          worker.postMessage({ type: "patch_set_param", nodeId: node.node_id, paramName: p.name, value: chk.checked });
          renderNodes();
          scheduleEval(80);
        });
        const sp = document.createElement("span");
        sp.textContent = p.name;
        lbl.append(chk, sp);
        wrap.appendChild(lbl);
      }

      inspectorFormEl.appendChild(wrap);
    }
  }

  // Toolbar actions
  presetSel.addEventListener("change", () => {
    if (!state.ready) return;
    worker.postMessage({ type: "patch_load_preset", preset: presetSel.value });
  });

  document.getElementById("pb-load-demo").addEventListener("click", () => {
    const srcNode = state.graph.nodes.find((n) => n.type_id === "builtin:source");
    if (!srcNode) return;
    sendImageToSourceNode(srcNode.node_id, makeDemoGridCanvas(720, 480, 0), "demo_grid.png");
  });

  document.getElementById("pb-fit-btn").addEventListener("click", fitView);
  document.getElementById("pb-render-btn").addEventListener("click", () => runEval(false));
  document.getElementById("pb-export-btn").addEventListener("click", () => runEval(true));

  document.getElementById("pb-save-json").addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(state.graph, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "vaporwave_patch.vppatch.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 2000);
  });

  document.getElementById("pb-load-json").addEventListener("change", async (e) => {
    const f = e.target.files?.[0];
    if (!f) return;
    const text = await f.text();
    worker.postMessage({ type: "patch_load_json", json: text });
  });

  // Public hooks called from app.js worker message handler
  return {
    initFromCatalog(payload) {
      if (!payload) return;
      state.ready = true;
      state.signalColors = payload.signal_colors || {};
      state.catalog.clear();
      for (const spec of payload.modules || []) {
        state.catalog.set(spec.type_id, spec);
      }
      state.graph = payload.graph || { nodes: [], edges: [] };
      renderPalette();
      renderNodes();
      renderInspector();
      fitView();
      statusEl.textContent = `${state.catalog.size} modules ready`;
    },

    onGraphUpdate(msg) {
      state.graph = msg.graph;
      if (msg.selectedNodeId) state.selectedNodeId = msg.selectedNodeId;
      if (!msg.silent) {
        renderNodes();
        renderInspector();
        scheduleEval(60);
      }
    },

    onEvalResult(msg) {
      if (msg.id >= state.evalId) setLoading(false);
      state.nodeStatus = msg.nodeStatus || {};
      state.nodeErrors = msg.nodeErrors || {};

      // Update status LEDs
      for (const [nid, st] of Object.entries(state.nodeStatus)) {
        const led = nodesLayer.querySelector(`.pb-node[data-node-id="${nid}"] .pb-led`);
        if (led) {
          led.className = `pb-led led-${st}`;
          led.title = state.nodeErrors[nid] || st;
        }
      }

      // Update embedded CRT Monitor canvases
      for (const [nid, imgInfo] of Object.entries(msg.crts || {})) {
        const c = state.crtCanvases.get(nid);
        if (!c) continue;
        c.width = imgInfo.width;
        c.height = imgInfo.height;
        const arr = new Uint8ClampedArray(imgInfo.buffer);
        c.getContext("2d").putImageData(new ImageData(arr, imgInfo.width, imgInfo.height), 0, 0);
      }

      // Update Master Out preview (or download full-res PNG on export)
      if (msg.master) {
        const arr = new Uint8ClampedArray(msg.master.buffer);
        const imgData = new ImageData(arr, msg.master.width, msg.master.height);
        if (msg.isExport) {
          const exp = document.createElement("canvas");
          exp.width = msg.master.width;
          exp.height = msg.master.height;
          exp.getContext("2d").putImageData(imgData, 0, 0);
          downloadCanvasPng(exp, "patchbay_master_out.png");
          statusEl.textContent = `Exported ${msg.master.width}x${msg.master.height} (${msg.elapsedMs}ms)`;
        } else {
          masterCanvas.width = msg.master.width;
          masterCanvas.height = msg.master.height;
          masterCtx.putImageData(imgData, 0, 0);
          statusEl.textContent = `Master ${msg.master.width}x${msg.master.height} · ${msg.elapsedMs}ms`;
        }
      } else {
        statusEl.textContent = `Evaluated (${msg.elapsedMs}ms) — load an image into SRC A`;
      }
    },

    onError(msg) {
      setLoading(false);
      statusEl.textContent = `Patchbay error: ${msg.message}`;
    },

    onTabShown() {
      applyWorldTransform();
      requestAnimationFrame(renderCables);
    },
  };
}
