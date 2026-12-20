/* Phase 3C: Browser capability checks, mobile RAM guardrail & 4-image stack helper */

const RAW_EXTS = new Set(["arw", "dng", "nef", "cr2", "cr3", "raf", "orf", "rw2"]);

export function inspectPixelShiftFiles(fileList) {
  const files = Array.from(fileList || []);
  const totalMB = files.reduce((sum, f) => sum + f.size, 0) / (1024 * 1024);
  const deviceMemGB = navigator.deviceMemory || null;
  const isMobile = /Android|iPhone|iPad|iPod/i.test(navigator.userAgent);

  const hasRaw = files.some((f) => {
    const ext = f.name.split(".").pop()?.toLowerCase() || "";
    return RAW_EXTS.has(ext);
  });

  const warnings = [];
  if (files.length !== 4) {
    warnings.push(`Select exactly 4 files (currently ${files.length}).`);
  }
  if (hasRaw) {
    warnings.push(
      "Sony .ARW / camera RAW decoding requires native LibRaw (desktop app `core.pixelshift`) or a dedicated LibRaw-WASM build. " +
      "In the browser, you can stack 4 PNG/JPEG/WebP exports immediately, or run `python -m core.pixelshift` on desktop for full 16-bit/32-bit EXR RAW reconstruction."
    );
  }
  if ((isMobile || (deviceMemGB && deviceMemGB <= 4)) && totalMB > 40) {
    warnings.push(
      `Mobile RAM Guardrail: Selected files total ${totalMB.toFixed(1)} MB` +
      (deviceMemGB ? ` on a ~${deviceMemGB} GB device` : "") +
      ". Large 4-shot sets will be downscaled to prevent mobile browser tab crashes."
    );
  }

  return {
    files,
    totalMB,
    hasRaw,
    isMobile,
    deviceMemGB,
    canRunInBrowser: files.length === 4 && !hasRaw,
    warnings,
  };
}

export async function decodeImageToRGBA(file, maxDim = 1600) {
  const bitmap = await createImageBitmap(file);
  let { width, height } = bitmap;
  if (maxDim && Math.max(width, height) > maxDim) {
    const scale = maxDim / Math.max(width, height);
    width = Math.max(1, Math.round(width * scale));
    height = Math.max(1, Math.round(height * scale));
  }
  const off = document.createElement("canvas");
  off.width = width;
  off.height = height;
  const ctx = off.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, width, height);
  bitmap.close();
  const imgData = ctx.getImageData(0, 0, width, height);
  return { width, height, buffer: imgData.data.buffer };
}
