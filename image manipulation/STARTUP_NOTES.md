# Vaporwave Web Suite — Startup & Deployment Notes

Operational playbook for deploying, running, and updating the **Vaporwave Image Processing Suite** web app on a Raspberry Pi behind a Cloudflare Tunnel.

---

## Architecture Overview

- **100% Client-Side Static App:** All image processing runs in the visitor's browser via Pyodide WASM (NumPy + OpenCV loaded from `cdn.jsdelivr.net`) and WebGL2.
- **Zero Pi Dependencies:** The Raspberry Pi only serves static files (~808 KB) using Python 3's standard library (`web/serve.py`). No `venv`, `opencv`, `numpy`, `PyQt6`, `rawpy`, or `OpenEXR` is required on the Pi.
- **Public URL:** `https://image.izkavan.com`
- **Local Bind:** `127.0.0.1:9001`
- **Pi Directory:** `~/vaporwave-web/` (containing the `web/` folder)

---

## Initial Setup (From Scratch)

### 1. Sync Python Assets (Dev Machine)
Before copying files to the Pi, sync the latest `modes/`, `core/`, `lens_profiles/`, `utils.py`, and `compositor.py` into `web/py/`:

```bash
python3 "image manipulation/web/sync_assets.py"
```

This generates/refreshes `web/py/` and `web/py/manifest.json`.

### 2. Copy Files to the Raspberry Pi
Copy the `web/` folder into `~/vaporwave-web/web/` on the Pi (no need to copy `venv/`, desktop PyQt files, or test images):

```bash
mkdir -p ~/vaporwave-web
# From dev machine:
rsync -av --delete --exclude='__pycache__' "image manipulation/web/" <pi-user>@<pi-host>:~/vaporwave-web/web/
```

### 3. Start & Persist the Service with PM2 (On the Pi)
Start `serve.py` using system `python3` bound to localhost on port `9001`:

```bash
pm2 start ~/vaporwave-web/web/serve.py \
  --name vaporwave-web \
  --interpreter python3 \
  -- --host 127.0.0.1 --port 9001
```

Save the PM2 process list so it survives reboots:

```bash
pm2 save
```

*(If PM2 startup hasn't been configured on the Pi yet, run `pm2 startup` and execute the command it outputs, then run `pm2 save` again.)*

Verify it is running locally:

```bash
pm2 status vaporwave-web
curl -I http://127.0.0.1:9001/
```

### 4. Configure Cloudflare Tunnel
In the Cloudflare Zero Trust dashboard (or `cloudflared` `config.yml`), add a Public Hostname route:

| Setting | Value |
| :--- | :--- |
| **Hostname** | `image.izkavan.com` |
| **Service Type** | `HTTP` |
| **URL** | `localhost:9001` (or `127.0.0.1:9001`) |

Cloudflare automatically terminates HTTPS, which also enables PWA installation (`manifest.webmanifest` + `sw.js`) on mobile and desktop browsers.

---

## Deploying Updates

Whenever you edit `web/` files or any Python modules (`modes/`, `core/`, `lens_profiles/`, `utils.py`, `compositor.py`):

1. **Re-sync assets on dev machine:**
   ```bash
   python3 "image manipulation/web/sync_assets.py"
   ```
2. *(Optional)* If you made breaking frontend/asset changes and want to force mobile PWAs to refresh their cache immediately, bump `CACHE_NAME` in `web/sw.js` (e.g., `vaporwave-pwa-v6` → `vaporwave-pwa-v7`).
3. **Push updated `web/` folder to the Pi:**
   ```bash
   rsync -av --delete --exclude='__pycache__' "image manipulation/web/" <pi-user>@<pi-host>:~/vaporwave-web/web/
   ```
4. **Restart PM2** *(usually not required for static file edits, only needed if `serve.py` itself changed)*:
   ```bash
   pm2 restart vaporwave-web
   ```

---

## Day-2 Operations & Troubleshooting

- **Check status / logs:**
  ```bash
  pm2 status vaporwave-web
  pm2 logs vaporwave-web --lines 50
  ```
- **Restart / stop:**
  ```bash
  pm2 restart vaporwave-web
  pm2 stop vaporwave-web
  ```
- **Stale UI on phone/browser:**
  `web/serve.py` sends `Cache-Control: no-cache` and `web/sw.js` uses a network-first fetch strategy. If a device still shows old files, bump `CACHE_NAME` in `web/sw.js` or hard-reload / clear site data.
- **WASM / Pyodide fails to boot:**
  `web/worker.js` fetches Pyodide + NumPy + OpenCV from `https://cdn.jsdelivr.net/pyodide/v0.27.4/full/`. Confirm the client device can reach `cdn.jsdelivr.net` (the Pi itself does not need to proxy this).
- **Port conflict on `9001`:**
  Check what is bound to `9001` with `ss -tulpn | grep 9001`. If you change the port, update both the PM2 start command (delete & recreate, then `pm2 save`) and the Cloudflare Tunnel target.
