import argparse
import sys
import cv2
import numpy as np
import os
import itertools

# TODO: Future GUI developers can import the functions below without invoking the CLI.
# The methods are cleanly isolated and only rely on numpy arrays representing images.

def align_images(img_r, img_g, img_b):
    h_r, w_r = img_r.shape[:2]
    h_g, w_g = img_g.shape[:2]
    h_b, w_b = img_b.shape[:2]

    min_h = min(h_r, h_g, h_b)
    min_w = min(w_r, w_g, w_b)

    def crop_center(img, crop_h, crop_w):
        h, w = img.shape[:2]
        start_x = w // 2 - crop_w // 2
        start_y = h // 2 - crop_h // 2
        return img[start_y:start_y+crop_h, start_x:start_x+crop_w]

    return crop_center(img_r, min_h, min_w), crop_center(img_g, min_h, min_w), crop_center(img_b, min_h, min_w)

def composite_direct_rgb(img_r, img_g, img_b):
    r = img_r[:, :, 2]
    g = img_g[:, :, 1]
    b = img_b[:, :, 0]
    return cv2.merge([b, g, r])

def composite_bayer(img_r, img_g, img_b):
    h, w = img_r.shape[:2]
    bayer = np.zeros((h, w), dtype=np.uint8)

    r = img_r[:, :, 2]
    g = img_g[:, :, 1]
    b = img_b[:, :, 0]

    bayer[0::2, 0::2] = r[0::2, 0::2]
    bayer[0::2, 1::2] = g[0::2, 1::2]
    bayer[1::2, 0::2] = g[1::2, 0::2]
    bayer[1::2, 1::2] = b[1::2, 1::2]

    demosaiced = cv2.cvtColor(bayer, cv2.COLOR_BAYER_BG2BGR)
    return bayer, demosaiced

def composite_luma_chroma(img_r, img_g, img_b):
    lab_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2LAB)
    lab_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2LAB)
    lab_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2LAB)
    
    L = lab_g[:, :, 0]
    A = lab_r[:, :, 1]
    B_chan = lab_b[:, :, 2]
    
    merged = cv2.merge([L, A, B_chan])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def composite_frequency_separation(img_r, img_g, img_b, hf_img_choice, mf_img_choice, lf_img_choice):
    blur_kernel = (21, 21)
    
    def get_lf_hf(img):
        lf = cv2.GaussianBlur(img, blur_kernel, 0)
        hf = img.astype(np.int16) - lf.astype(np.int16)
        return lf, hf

    img_map = {'R': img_r, 'G': img_g, 'B': img_b}
    
    if lf_img_choice in img_map:
        lf, _ = get_lf_hf(img_map[lf_img_choice])
        base = lf.astype(np.int16)
    else:
        base = np.zeros(img_r.shape, dtype=np.int16)
        
    if mf_img_choice in img_map:
        _, hf_mid = get_lf_hf(img_map[mf_img_choice])
        base = base + (hf_mid // 2)
        
    if hf_img_choice in img_map:
        _, hf = get_lf_hf(img_map[hf_img_choice])
        base = base + hf
        
    base = np.clip(base, 0, 255).astype(np.uint8)
    return base

def composite_false_color(img_r, img_g, img_b):
    r = img_r.astype(np.float32)
    g = img_g.astype(np.float32)
    b = img_b.astype(np.float32)
    
    out_r = (r[:,:,2] * 0.5 + g[:,:,2] * 0.5)
    out_g = (g[:,:,1] * 0.5 + b[:,:,1] * 0.5)
    out_b = (b[:,:,0] * 0.5 + r[:,:,0] * 0.5)
    
    out = cv2.merge([out_b, out_g, out_r])
    return np.clip(out, 0, 255).astype(np.uint8)

def composite_bitwise_glitch(img_1, img_2, operator):
    if operator == 'AND':
        return cv2.bitwise_and(img_1, img_2)
    elif operator == 'OR':
        return cv2.bitwise_or(img_1, img_2)
    elif operator == 'XOR':
        return cv2.bitwise_xor(img_1, img_2)
    return img_1

def composite_threshold_mask(img_r, img_g, img_b):
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    mask = gray_r > 127
    mask_3c = np.stack([mask]*3, axis=-1)
    
    out = np.where(mask_3c, img_b, img_g)
    return out.astype(np.uint8)

def composite_ndvi(img_nir, img_red, colormap=False):
    nir = cv2.cvtColor(img_nir, cv2.COLOR_BGR2GRAY).astype(np.float32)
    red = cv2.cvtColor(img_red, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    num = nir - red
    den = nir + red + 1e-5
    ndvi = num / den
    
    ndvi_norm = ((ndvi + 1.0) / 2.0 * 255).astype(np.uint8)
    
    if colormap:
        return cv2.applyColorMap(ndvi_norm, cv2.COLORMAP_SUMMER)
    
    return np.stack([ndvi_norm]*3, axis=-1)

def composite_thermal(img_target):
    gray = cv2.cvtColor(img_target, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

def composite_aerochrome(img_ir, img_red, img_green):
    r_chan = cv2.cvtColor(img_ir, cv2.COLOR_BGR2GRAY)
    g_chan = cv2.cvtColor(img_red, cv2.COLOR_BGR2GRAY)
    b_chan = cv2.cvtColor(img_green, cv2.COLOR_BGR2GRAY)
    
    out = cv2.merge([b_chan, g_chan, r_chan])
    
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.2, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.1, 0, 255)
    
    hsv = hsv.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def composite_pca(img_r, img_g, img_b, mapping):
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    
    h, w = gray_r.shape
    
    data = np.stack([gray_r.flatten(), gray_g.flatten(), gray_b.flatten()], axis=1)
    
    mean = np.mean(data, axis=0)
    data_centered = data - mean
    
    cov = np.cov(data_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    sort_idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, sort_idx]
    
    pca_data = np.dot(data_centered, eigenvectors)
    
    pc1 = pca_data[:, 0]
    pc2 = pca_data[:, 1]
    pc3 = pca_data[:, 2]
    
    def norm_pc(pc):
        pc_min = np.min(pc)
        pc_max = np.max(pc)
        if pc_max == pc_min:
            return np.zeros_like(pc, dtype=np.uint8)
        return ((pc - pc_min) / (pc_max - pc_min) * 255).astype(np.uint8)
        
    pc1_norm = norm_pc(pc1).reshape(h, w)
    pc2_norm = norm_pc(pc2).reshape(h, w)
    pc3_norm = norm_pc(pc3).reshape(h, w)
    
    pcs = [pc1_norm, pc2_norm, pc3_norm]
    
    b = pcs[mapping[2]]
    g = pcs[mapping[1]]
    r = pcs[mapping[0]]
    
    return cv2.merge([b, g, r])

def composite_pixel_sort(img, direction='vertical'):
    if direction == 'horizontal':
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        
    b, g, r = cv2.split(img.astype(np.int32))
    dom = np.argmax(img, axis=2)
    dom_mapped = (2 - dom)
    
    L = 0.299*r + 0.587*g + 0.114*b
    
    sorted_idx = np.lexsort((-L, dom_mapped), axis=0)
    
    out = np.zeros_like(img)
    rows, cols = img.shape[:2]
    col_indices = np.arange(cols)
    out = img[sorted_idx, col_indices[None, :]]
    
    if direction == 'horizontal':
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
    return out

def composite_zonal_sort(img, shape='circle', size_pct=50, direction='vertical'):
    if direction == 'horizontal':
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        
    rows, cols = img.shape[:2]
    mask = np.zeros((rows, cols), dtype=bool)
    
    cy, cx = rows // 2, cols // 2
    
    if shape in ['circle', 'inverse_circle']:
        r = min(rows, cols) * (size_pct / 200.0)
        y, x = np.ogrid[:rows, :cols]
        dist_sq = (x - cx)**2 + (y - cy)**2
        if shape == 'circle':
            mask = dist_sq <= r**2
        else:
            mask = dist_sq > r**2
            
    elif shape in ['square', 'inverse_square']:
        r = int(min(rows, cols) * (size_pct / 200.0))
        if shape == 'square':
            mask[cy-r:cy+r, cx-r:cx+r] = True
        else:
            mask[:] = True
            mask[cy-r:cy+r, cx-r:cx+r] = False

    out = img.copy()
    b, g, r_chan = cv2.split(img.astype(np.int32))
    dom = np.argmax(img, axis=2)
    dom_mapped = (2 - dom)
    L = 0.299*r_chan + 0.587*g + 0.114*b
    
    for c in range(cols):
        masked_idx = np.where(mask[:, c])[0]
        if len(masked_idx) > 0:
            dom_c = dom_mapped[masked_idx, c]
            L_c = L[masked_idx, c]
            sorted_order = np.lexsort((-L_c, dom_c))
            out[masked_idx, c] = img[masked_idx[sorted_order], c]
            
    if direction == 'horizontal':
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
        
    return out

def composite_contrast_flips(img, direction='horizontal', threshold=30, window=3):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    out = img.copy()
    
    if direction == 'horizontal':
        diff = np.abs(gray[:, window:] - gray[:, :-window])
        y_idx, x_idx = np.where(diff > threshold)
        for y, x_start in zip(y_idx, x_idx):
            center = x_start + window // 2
            start = max(0, center - window)
            end = min(img.shape[1], center + window)
            out[y, start:end] = out[y, start:end][::-1]
            
    elif direction == 'vertical':
        diff = np.abs(gray[window:, :] - gray[:-window, :])
        y_idx, x_idx = np.where(diff > threshold)
        for y_start, x in zip(y_idx, x_idx):
            center = y_start + window // 2
            start = max(0, center - window)
            end = min(img.shape[0], center + window)
            out[start:end, x] = out[start:end, x][::-1]
            
    return out

def composite_chromatic_tear(img_r, img_g, img_b, threshold=30, window=3):
    flip_r = composite_contrast_flips(img_r, direction='vertical', threshold=threshold, window=window)
    flip_b = composite_contrast_flips(img_b, direction='horizontal', threshold=threshold, window=window)
    return cv2.merge([flip_b[:,:,0], img_g[:,:,1], flip_r[:,:,2]])

def composite_cross_hatch(img, threshold=30, window=3):
    h_flip = composite_contrast_flips(img, direction='horizontal', threshold=threshold, window=window)
    return composite_contrast_flips(h_flip, direction='vertical', threshold=threshold, window=window)

def composite_ghost_echo(img, direction='horizontal', threshold=30, window=3, opacity_pct=40):
    flipped = composite_contrast_flips(img, direction=direction, threshold=threshold, window=window)
    alpha = opacity_pct / 100.0
    return cv2.addWeighted(flipped, alpha, img, 1.0 - alpha, 0)

def composite_edge_bitwise(img, direction='horizontal', threshold=30, window=3, operator='XOR'):
    flipped = composite_contrast_flips(img, direction=direction, threshold=threshold, window=window)
    
    if operator == 'AND': return cv2.bitwise_and(img, flipped)
    elif operator == 'OR': return cv2.bitwise_or(img, flipped)
    elif operator == 'XOR': return cv2.bitwise_xor(img, flipped)
    elif operator == 'NAND': return cv2.bitwise_not(cv2.bitwise_and(img, flipped))
    elif operator == 'NOR': return cv2.bitwise_not(cv2.bitwise_or(img, flipped))
    elif operator == 'XAND': return cv2.bitwise_not(cv2.bitwise_xor(img, flipped))
    return cv2.bitwise_xor(img, flipped)

def composite_neutral_isolation(img, threshold_pct=15):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    avg_L = np.mean(gray)
    
    rng = 255 * (threshold_pct / 100.0)
    
    mask = (gray > (avg_L - rng)) & (gray < (avg_L + rng))
    mask_3c = np.stack([mask]*3, axis=-1)
    
    no_neutrals = img.copy()
    no_neutrals[mask_3c] = 0
    
    only_neutrals = img.copy()
    only_neutrals[~mask_3c] = 0
    
    return no_neutrals, only_neutrals

def composite_channel_quantization(img_r, img_g, img_b, mapping):
    def quantize(img, level):
        if level == 'High': return img
        elif level == 'Mid': return (img // 16) * 16
        elif level == 'Low': return (img // 128) * 128
        return img
        
    out_r = quantize(img_r[:,:,2], mapping.get('R', 'High'))
    out_g = quantize(img_g[:,:,1], mapping.get('G', 'High'))
    out_b = quantize(img_b[:,:,0], mapping.get('B', 'High'))
    return cv2.merge([out_b, out_g, out_r])

def composite_asymmetric_compression(img_r, img_g, img_b, target_channel='G', quality=5):
    r = img_r[:,:,2]
    g = img_g[:,:,1]
    b = img_b[:,:,0]
    
    if target_channel == 'R':
        _, enc = cv2.imencode('.jpg', r, [cv2.IMWRITE_JPEG_QUALITY, quality])
        r = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    elif target_channel == 'G':
        _, enc = cv2.imencode('.jpg', g, [cv2.IMWRITE_JPEG_QUALITY, quality])
        g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    elif target_channel == 'B':
        _, enc = cv2.imencode('.jpg', b, [cv2.IMWRITE_JPEG_QUALITY, quality])
        b = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        
    return cv2.merge([b, g, r])

def composite_edge_masks(img_r, img_g, img_b, edge_driver='R', keep_edges=True):
    r = img_r[:,:,2]
    g = img_g[:,:,1]
    b = img_b[:,:,0]
    
    if edge_driver == 'R': driver = r
    elif edge_driver == 'G': driver = g
    else: driver = b
    
    edges = cv2.Canny(driver, 100, 200)
    mask = edges > 0
    if not keep_edges:
        mask = ~mask
        
    out = cv2.merge([b, g, r])
    out[~mask] = 0
    return out

def composite_frequency_inversion(img_r, img_g, img_b, target_channel='R'):
    r = img_r[:,:,2].astype(np.int32)
    g = img_g[:,:,1].astype(np.int32)
    b = img_b[:,:,0].astype(np.int32)
    
    def invert_hf(chan):
        blur = cv2.GaussianBlur(chan.astype(np.uint8), (21, 21), 0).astype(np.int32)
        hf = chan - blur
        hf_inv = -hf
        return np.clip(blur + hf_inv, 0, 255).astype(np.uint8)
        
    if target_channel == 'R': r = invert_hf(r)
    else: r = r.astype(np.uint8)
    
    if target_channel == 'G': g = invert_hf(g)
    else: g = g.astype(np.uint8)
    
    if target_channel == 'B': b = invert_hf(b)
    else: b = b.astype(np.uint8)
    
    return cv2.merge([b, g, r])

def run_all_modes(img_r, img_g, img_b, output_prefix):
    print("\n--- Running Mode 0: Bulk Export All Permutations ---")
    
    # 0. Save Raw Isolated Channels
    r_only = np.zeros_like(img_r)
    r_only[:, :, 2] = img_r[:, :, 2]
    cv2.imwrite(f"{output_prefix}_raw_pure_red.png", r_only)
    
    g_only = np.zeros_like(img_g)
    g_only[:, :, 1] = img_g[:, :, 1]
    cv2.imwrite(f"{output_prefix}_raw_pure_green.png", g_only)
    
    b_only = np.zeros_like(img_b)
    b_only[:, :, 0] = img_b[:, :, 0]
    cv2.imwrite(f"{output_prefix}_raw_pure_blue.png", b_only)
    print("Saved Raw isolated channels.")

    # 0b. Save Calculated Luminance Grayscale
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
    gray_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(f"{output_prefix}_luminance_red.png", gray_r)
    cv2.imwrite(f"{output_prefix}_luminance_green.png", gray_g)
    cv2.imwrite(f"{output_prefix}_luminance_blue.png", gray_b)
    print("Saved calculated luminance grayscales.")

    # Static Modes
    cv2.imwrite(f"{output_prefix}_mode1_direct_rgb.png", composite_direct_rgb(img_r, img_g, img_b))
    bayer, demosaiced = composite_bayer(img_r, img_g, img_b)
    cv2.imwrite(f"{output_prefix}_mode2_bayer_mosaiced.png", bayer)
    cv2.imwrite(f"{output_prefix}_mode2_bayer_demosaiced.png", demosaiced)
    cv2.imwrite(f"{output_prefix}_mode3_luma_chroma.png", composite_luma_chroma(img_r, img_g, img_b))
    cv2.imwrite(f"{output_prefix}_mode5_false_color.png", composite_false_color(img_r, img_g, img_b))
    cv2.imwrite(f"{output_prefix}_mode7_threshold_mask.png", composite_threshold_mask(img_r, img_g, img_b))
    cv2.imwrite(f"{output_prefix}_mode10_aerochrome.png", composite_aerochrome(img_r, img_g, img_b))
    print("Saved static Modes (1, 2, 3, 5, 7, 10).")

    # Mode 4 Permutations
    perms4 = list(itertools.permutations(['R', 'G', 'B']))
    for p in perms4:
        hf, mf, lf = p
        out = composite_frequency_separation(img_r, img_g, img_b, hf, mf, lf)
        cv2.imwrite(f"{output_prefix}_mode4_FreqSep_H-{hf}_M-{mf}_L-{lf}.png", out)
    print("Saved Mode 4 (Frequency Separation) permutations.")

    # Mode 6 Permutations
    img_map = {'Red': img_r, 'Green': img_g, 'Blue': img_b}
    pairs = [('Red', 'Green'), ('Red', 'Blue'), ('Green', 'Blue')]
    operators = ['AND', 'OR', 'XOR']
    for p1, p2 in pairs:
        for op in operators:
            out = composite_bitwise_glitch(img_map[p1], img_map[p2], op)
            cv2.imwrite(f"{output_prefix}_mode6_Bitwise_{p1}_{op}_{p2}.png", out)
    print("Saved Mode 6 (Bitwise Glitch) permutations.")

    # Mode 8 Permutations (NDVI)
    for p1, p2 in pairs:
        out_gray = composite_ndvi(img_map[p1], img_map[p2], colormap=False)
        out_color = composite_ndvi(img_map[p1], img_map[p2], colormap=True)
        cv2.imwrite(f"{output_prefix}_mode8_NDVI_IR-{p1}_Red-{p2}_Gray.png", out_gray)
        cv2.imwrite(f"{output_prefix}_mode8_NDVI_IR-{p1}_Red-{p2}_Color.png", out_color)
        out_gray = composite_ndvi(img_map[p2], img_map[p1], colormap=False)
        out_color = composite_ndvi(img_map[p2], img_map[p1], colormap=True)
        cv2.imwrite(f"{output_prefix}_mode8_NDVI_IR-{p2}_Red-{p1}_Gray.png", out_gray)
        cv2.imwrite(f"{output_prefix}_mode8_NDVI_IR-{p2}_Red-{p1}_Color.png", out_color)
    print("Saved Mode 8 (NDVI) permutations.")

    # Mode 9 (Thermal)
    cv2.imwrite(f"{output_prefix}_mode9_Thermal_RedImage.png", composite_thermal(img_r))
    cv2.imwrite(f"{output_prefix}_mode9_Thermal_GreenImage.png", composite_thermal(img_g))
    cv2.imwrite(f"{output_prefix}_mode9_Thermal_BlueImage.png", composite_thermal(img_b))
    print("Saved Mode 9 (Thermal) permutations.")

    # Mode 11 (PCA) Permutations
    perms11 = list(itertools.permutations([0, 1, 2]))
    for p in perms11:
        out = composite_pca(img_r, img_g, img_b, p)
        cv2.imwrite(f"{output_prefix}_mode11_PCA_R-PC{p[0]+1}_G-PC{p[1]+1}_B-PC{p[2]+1}.png", out)
    print("Saved Mode 11 (PCA) permutations.")

    # Mode 12 (Pixel Sort)
    for d in ['vertical', 'horizontal']:
        cv2.imwrite(f"{output_prefix}_mode12_PixelSort_{d}_RedImage.png", composite_pixel_sort(img_r, direction=d))
        cv2.imwrite(f"{output_prefix}_mode12_PixelSort_{d}_GreenImage.png", composite_pixel_sort(img_g, direction=d))
        cv2.imwrite(f"{output_prefix}_mode12_PixelSort_{d}_BlueImage.png", composite_pixel_sort(img_b, direction=d))
        img_rgb = composite_direct_rgb(img_r, img_g, img_b)
        cv2.imwrite(f"{output_prefix}_mode12_PixelSort_{d}_FullColor.png", composite_pixel_sort(img_rgb, direction=d))
    print("Saved Mode 12 (Pixel Sorting).")

    # Mode 13 (Zonal Sort)
    shapes = ['circle', 'inverse_circle', 'square', 'inverse_square']
    for d in ['vertical', 'horizontal']:
        for shape in shapes:
            cv2.imwrite(f"{output_prefix}_mode13_ZonalSort_{shape}_{d}_RedImage.png", composite_zonal_sort(img_r, shape=shape, size_pct=50, direction=d))
            cv2.imwrite(f"{output_prefix}_mode13_ZonalSort_{shape}_{d}_GreenImage.png", composite_zonal_sort(img_g, shape=shape, size_pct=50, direction=d))
            cv2.imwrite(f"{output_prefix}_mode13_ZonalSort_{shape}_{d}_BlueImage.png", composite_zonal_sort(img_b, shape=shape, size_pct=50, direction=d))
            cv2.imwrite(f"{output_prefix}_mode13_ZonalSort_{shape}_{d}_FullColor.png", composite_zonal_sort(img_rgb, shape=shape, size_pct=50, direction=d))
    print("Saved Mode 13 (Zonal Sort) permutations.")

    # Mode 14 (Contrast Flips & Compounds)
    directions = ['horizontal', 'vertical']
    dyn_win = max(3, min(img_r.shape[:2]) // 50)
    for t in [15, 30]:
        for d in directions:
            cv2.imwrite(f"{output_prefix}_mode14_ContrastFlips_{d}_T{t}_RedImage.png", composite_contrast_flips(img_r, direction=d, threshold=t, window=dyn_win))
            cv2.imwrite(f"{output_prefix}_mode14_ContrastFlips_{d}_T{t}_GreenImage.png", composite_contrast_flips(img_g, direction=d, threshold=t, window=dyn_win))
            cv2.imwrite(f"{output_prefix}_mode14_ContrastFlips_{d}_T{t}_BlueImage.png", composite_contrast_flips(img_b, direction=d, threshold=t, window=dyn_win))
            cv2.imwrite(f"{output_prefix}_mode14_ContrastFlips_{d}_T{t}_FullColor.png", composite_contrast_flips(img_rgb, direction=d, threshold=t, window=dyn_win))
            
            cv2.imwrite(f"{output_prefix}_mode14_GhostEcho_{d}_T{t}_RedImage.png", composite_ghost_echo(img_r, direction=d, threshold=t, window=dyn_win, opacity_pct=40))
            cv2.imwrite(f"{output_prefix}_mode14_GhostEcho_{d}_T{t}_GreenImage.png", composite_ghost_echo(img_g, direction=d, threshold=t, window=dyn_win, opacity_pct=40))
            cv2.imwrite(f"{output_prefix}_mode14_GhostEcho_{d}_T{t}_BlueImage.png", composite_ghost_echo(img_b, direction=d, threshold=t, window=dyn_win, opacity_pct=40))
            cv2.imwrite(f"{output_prefix}_mode14_GhostEcho_{d}_T{t}_FullColor.png", composite_ghost_echo(img_rgb, direction=d, threshold=t, window=dyn_win, opacity_pct=40))

            for op in ['XOR', 'AND', 'OR', 'NAND', 'XAND', 'NOR']:
                cv2.imwrite(f"{output_prefix}_mode14_EdgeBitwise_{op}_{d}_T{t}_RedImage.png", composite_edge_bitwise(img_r, direction=d, threshold=t, window=dyn_win, operator=op))
                cv2.imwrite(f"{output_prefix}_mode14_EdgeBitwise_{op}_{d}_T{t}_GreenImage.png", composite_edge_bitwise(img_g, direction=d, threshold=t, window=dyn_win, operator=op))
                cv2.imwrite(f"{output_prefix}_mode14_EdgeBitwise_{op}_{d}_T{t}_BlueImage.png", composite_edge_bitwise(img_b, direction=d, threshold=t, window=dyn_win, operator=op))
                cv2.imwrite(f"{output_prefix}_mode14_EdgeBitwise_{op}_{d}_T{t}_FullColor.png", composite_edge_bitwise(img_rgb, direction=d, threshold=t, window=dyn_win, operator=op))

        cv2.imwrite(f"{output_prefix}_mode14_CrossHatch_T{t}_RedImage.png", composite_cross_hatch(img_r, threshold=t, window=dyn_win))
        cv2.imwrite(f"{output_prefix}_mode14_CrossHatch_T{t}_GreenImage.png", composite_cross_hatch(img_g, threshold=t, window=dyn_win))
        cv2.imwrite(f"{output_prefix}_mode14_CrossHatch_T{t}_BlueImage.png", composite_cross_hatch(img_b, threshold=t, window=dyn_win))
        cv2.imwrite(f"{output_prefix}_mode14_CrossHatch_T{t}_FullColor.png", composite_cross_hatch(img_rgb, threshold=t, window=dyn_win))
        
        cv2.imwrite(f"{output_prefix}_mode14_ChromaticTear_T{t}.png", composite_chromatic_tear(img_r, img_g, img_b, threshold=t, window=dyn_win))
    print("Saved Mode 14 (Contrast Flips & Compounds) permutations.")

    # Mode 15 (Neutral Isolation)
    no_neutrals_r, only_neutrals_r = composite_neutral_isolation(img_r, threshold_pct=15)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_RedImage.png", no_neutrals_r)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_RedImage.png", only_neutrals_r)
    
    no_neutrals_g, only_neutrals_g = composite_neutral_isolation(img_g, threshold_pct=15)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_GreenImage.png", no_neutrals_g)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_GreenImage.png", only_neutrals_g)

    no_neutrals_b, only_neutrals_b = composite_neutral_isolation(img_b, threshold_pct=15)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_BlueImage.png", no_neutrals_b)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_BlueImage.png", only_neutrals_b)
    
    no_neutrals_full, only_neutrals_full = composite_neutral_isolation(img_rgb, threshold_pct=15)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_FullColor.png", no_neutrals_full)
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_FullColor.png", only_neutrals_full)
    
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_Red+Green.png", cv2.add(no_neutrals_r, no_neutrals_g))
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_Red+Blue.png", cv2.add(no_neutrals_r, no_neutrals_b))
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_Green+Blue.png", cv2.add(no_neutrals_g, no_neutrals_b))
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_NoNeutrals_Red+Green+Blue.png", cv2.add(cv2.add(no_neutrals_r, no_neutrals_g), no_neutrals_b))

    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_Red+Green.png", cv2.add(only_neutrals_r, only_neutrals_g))
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_Red+Blue.png", cv2.add(only_neutrals_r, only_neutrals_b))
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_Green+Blue.png", cv2.add(only_neutrals_g, only_neutrals_b))
    cv2.imwrite(f"{output_prefix}_mode15_NeutralIso_OnlyNeutrals_Red+Green+Blue.png", cv2.add(cv2.add(only_neutrals_r, only_neutrals_g), only_neutrals_b))
    print("Saved Mode 15 (Neutral Isolation) permutations.")

    # Mode 16 (Channel Quantization)
    perms16 = list(itertools.permutations(['Low', 'Mid', 'High']))
    for p in perms16:
        mapping = {'R': p[0], 'G': p[1], 'B': p[2]}
        out = composite_channel_quantization(img_r, img_g, img_b, mapping)
        cv2.imwrite(f"{output_prefix}_mode16_Quantize_R-{p[0]}_G-{p[1]}_B-{p[2]}.png", out)
    print("Saved Mode 16 (Channel Quantization) permutations.")

    # Mode 17 (Asymmetric Compression)
    for c in ['R', 'G', 'B']:
        out = composite_asymmetric_compression(img_r, img_g, img_b, target_channel=c, quality=5)
        cv2.imwrite(f"{output_prefix}_mode17_DataMosh_Crushed{c}.png", out)
    print("Saved Mode 17 (Asymmetric Compression) permutations.")

    # Mode 18 (Edge Masks)
    for c in ['R', 'G', 'B']:
        out_keep = composite_edge_masks(img_r, img_g, img_b, edge_driver=c, keep_edges=True)
        cv2.imwrite(f"{output_prefix}_mode18_EdgeMasks_Driver{c}_KeepEdges.png", out_keep)
        out_toss = composite_edge_masks(img_r, img_g, img_b, edge_driver=c, keep_edges=False)
        cv2.imwrite(f"{output_prefix}_mode18_EdgeMasks_Driver{c}_TossEdges.png", out_toss)
    print("Saved Mode 18 (Edge Masks) permutations.")

    # Mode 19 (Frequency Inversion)
    for c in ['R', 'G', 'B']:
        out = composite_frequency_inversion(img_r, img_g, img_b, target_channel=c)
        cv2.imwrite(f"{output_prefix}_mode19_FreqInvert_{c}.png", out)
    print("Saved Mode 19 (Frequency Inversion) permutations.")

    print("\nBulk export complete!")

def main():
    parser = argparse.ArgumentParser(description="Composite three images into one using different rendering modes.")
    parser.add_argument("red_image", help="Path to the red channel image (or single image to use for all channels)")
    parser.add_argument("green_image", nargs="?", help="Path to the green channel image (optional)", default=None)
    parser.add_argument("blue_image", nargs="?", help="Path to the blue channel image (optional)", default=None)
    parser.add_argument("--output", help="Base name for the output image(s)", default="output")
    parser.add_argument("--strict-channels", action="store_true", help="Zero out all non-relevant color channels in the input images before processing.")
    parser.add_argument("--blend-channels", action="store_true", help="Interpret inputs as greyscale, maintaining luminance.")

    args = parser.parse_args()

    path_r = args.red_image
    
    if args.green_image is None and args.blue_image is None:
        single_image_mode = True
        path_g = path_r
        path_b = path_r
    else:
        single_image_mode = False
        path_g = args.green_image if args.green_image else path_r
        path_b = args.blue_image if args.blue_image else path_r

    if not os.path.exists(path_r) or not os.path.exists(path_g) or not os.path.exists(path_b):
        print("Error: One or more input file paths are invalid.")
        sys.exit(1)

    if single_image_mode:
        print("Single image provided. Automatically splitting into R, G, B channel maps...")
        img = cv2.imread(path_r)
        if img is None:
            print("Error: Could not decode input image.")
            sys.exit(1)
        b, g, r = cv2.split(img)
        # Store them natively to retain their raw color space, allowing OpenCV's 
        # standard luminance skew to apply during conversion.
        img_r = np.zeros_like(img)
        img_r[:, :, 2] = r
        
        img_g = np.zeros_like(img)
        img_g[:, :, 1] = g
        
        img_b = np.zeros_like(img)
        img_b[:, :, 0] = b
    else:
        img_r = cv2.imread(path_r)
        img_g = cv2.imread(path_g)
        img_b = cv2.imread(path_b)
        if img_r is None or img_g is None or img_b is None:
            print("Error: Could not decode one or more input images.")
            sys.exit(1)

    print("Aligning and cropping images...")
    img_r, img_g, img_b = align_images(img_r, img_g, img_b)
    print(f"Final aligned dimensions: {img_r.shape[1]}x{img_r.shape[0]}")

    if args.strict_channels:
        print("Applying strict channel isolation (tossing non-relevant data)...")
        img_r[:, :, 0] = 0
        img_r[:, :, 1] = 0
        img_g[:, :, 0] = 0
        img_g[:, :, 2] = 0
        img_b[:, :, 1] = 0
        img_b[:, :, 2] = 0
        
    # TODO: We should have an option to 'Scale the luminance based on the channel inputs', so that total luminance is governed by perceived brightness and not just raw data values.
    if args.blend_channels:
        print("Applying blend channel isolation (converting to perceptual monochrome)...")
        gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)
        gray_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
        img_r = np.stack([gray_r]*3, axis=-1)
        img_g = np.stack([gray_g]*3, axis=-1)
        img_b = np.stack([gray_b]*3, axis=-1)

    print("\nSelect Compositing Mode:")
    print("0. Run All Modes (Bulk Export)")
    print("1. Direct RGB Mapping")
    print("2. Bayer Matrix Inference (RGGB)")
    print("3. Luma/Chroma Split (LAB Mix)")
    print("4. Frequency Separation")
    print("5. False Color / Shifted Wavelengths")
    print("6. Bitwise Glitch Art")
    print("7. Threshold Masking")
    print("8. NDVI (Normalized Difference Vegetation Index)")
    print("9. Thermal LUT")
    print("10. Aerochrome Composite")
    print("11. PCA (Principal Component Analysis)")
    print("12. Pixel Sorting (Color Dominance)")
    print("13. Zonal Sorting (Masked)")
    print("14. High Contrast Flips & Compounds (Data Bending)")
    print("15. Neutral Isolation (Luminance Bandpass)")
    print("16. Channel Quantization (Mismatched Bit-Depth)")
    print("17. Asymmetric Compression (Data Moshing)")
    print("18. Edge-Detection Masks")
    print("19. Frequency Inversion")

    while True:
        choice = input("Enter your choice (0-19): ").strip()
        if choice in [str(i) for i in range(0, 20)]:
            break
        print("Invalid choice.")

    if choice == '0':
        run_all_modes(img_r, img_g, img_b, args.output)
        return

    out_path = f"{args.output}_mode{choice}.png"
    img_map = {'1': img_r, '2': img_g, '3': img_b}
    img_names = {'1': 'Red', '2': 'Green', '3': 'Blue'}

    if choice == '1':
        print("\nProcessing Direct RGB Mapping...")
        out_img = composite_direct_rgb(img_r, img_g, img_b)
        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    elif choice == '2':
        print("\nProcessing Bayer Matrix Inference...")
        bayer_img, demosaiced_img = composite_bayer(img_r, img_g, img_b)
        cv2.imwrite(f"{args.output}_mode2_bayer_mosaiced.png", bayer_img)
        cv2.imwrite(f"{args.output}_mode2_bayer_demosaiced.png", demosaiced_img)
        print("Saved mosaiced and demosaiced images.")

    elif choice == '3':
        print("\nProcessing Luma/Chroma Split...")
        out_img = composite_luma_chroma(img_r, img_g, img_b)
        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    elif choice == '4':
        print("\nProcessing Frequency Separation...")
        hf = input("Which channel for High Frequency Details? (R, G, B, N): ").strip().upper()
        mf = input("Which channel for Mid Frequencies? (R, G, B, N): ").strip().upper()
        lf = input("Which channel for Low Frequency Color? (R, G, B, N): ").strip().upper()
        out_img = composite_frequency_separation(img_r, img_g, img_b, hf, mf, lf)
        out_path = f"{args.output}_mode4_{hf}{mf}{lf}.png"
        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    elif choice == '5':
        print("\nProcessing False Color...")
        out_img = composite_false_color(img_r, img_g, img_b)
        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    elif choice == '6':
        print("\nProcessing Bitwise Glitch Art...")
        c1 = input("Select first image (1=Red, 2=Green, 3=Blue): ").strip()
        c2 = input("Select second image (1=Red, 2=Green, 3=Blue): ").strip()
        op_choice = input("Select operator (1=AND, 2=OR, 3=XOR): ").strip()

        op_map = {'1': 'AND', '2': 'OR', '3': 'XOR'}
        op = op_map.get(op_choice, 'XOR')

        if c1 in img_map and c2 in img_map:
            out_img = composite_bitwise_glitch(img_map[c1], img_map[c2], op)
            out_path = f"{args.output}_mode6_{img_names[c1]}_{op}_{img_names[c2]}.png"
            cv2.imwrite(out_path, out_img)
            print(f"Saved output to {out_path}")
        else:
            print("Invalid image choices.")

    elif choice == '7':
        print("\nProcessing Threshold Masking...")
        out_img = composite_threshold_mask(img_r, img_g, img_b)
        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    elif choice == '8':
        print("\nProcessing NDVI...")
        c_ir = input("Select Infrared equivalent image (1=Red, 2=Green, 3=Blue): ").strip()
        c_r = input("Select Red equivalent image (1=Red, 2=Green, 3=Blue): ").strip()
        c_map = input("Output type? (1=Grayscale, 2=Color Map): ").strip()
        
        if c_ir in img_map and c_r in img_map:
            colormap = c_map == '2'
            out_img = composite_ndvi(img_map[c_ir], img_map[c_r], colormap=colormap)
            suffix = "Color" if colormap else "Gray"
            out_path = f"{args.output}_mode8_NDVI_IR-{img_names[c_ir]}_Red-{img_names[c_r]}_{suffix}.png"
            cv2.imwrite(out_path, out_img)
            print(f"Saved output to {out_path}")
        else:
            print("Invalid image choices.")

    elif choice == '9':
        print("\nProcessing Thermal LUT...")
        c = input("Select image to apply Thermal LUT (1=Red, 2=Green, 3=Blue): ").strip()
        if c in img_map:
            out_img = composite_thermal(img_map[c])
            out_path = f"{args.output}_mode9_Thermal_{img_names[c]}.png"
            cv2.imwrite(out_path, out_img)
            print(f"Saved output to {out_path}")
        else:
            print("Invalid image choice.")

    elif choice == '10':
        print("\nProcessing Aerochrome Composite...")
        out_img = composite_aerochrome(img_r, img_g, img_b)
        out_path = f"{args.output}_mode10_aerochrome.png"
        cv2.imwrite(out_path, out_img)
        print(f"Saved output to {out_path}")

    elif choice == '11':
        print("\nProcessing PCA Matrix...")
        perms11 = list(itertools.permutations([0, 1, 2]))
        print("Available PC Mappings (R, G, B):")
        for i, p in enumerate(perms11):
            print(f"{i+1}. PC{p[0]+1}, PC{p[1]+1}, PC{p[2]+1}")
        
        c = input("Select mapping index (1-6): ").strip()
        try:
            idx = int(c) - 1
            if 0 <= idx <= 5:
                p = perms11[idx]
                out_img = composite_pca(img_r, img_g, img_b, p)
                out_path = f"{args.output}_mode11_PCA_R-PC{p[0]+1}_G-PC{p[1]+1}_B-PC{p[2]+1}.png"
                cv2.imwrite(out_path, out_img)
                print(f"Saved output to {out_path}")
            else:
                print("Invalid choice.")
        except ValueError:
            print("Invalid input.")

    elif choice == '12':
        print("\nProcessing Pixel Sort...")
        c = input("Select image to sort (1=Red, 2=Green, 3=Blue): ").strip()
        if c in img_map:
            out_img = composite_pixel_sort(img_map[c])
            out_path = f"{args.output}_mode12_PixelSort_{img_names[c]}.png"
            cv2.imwrite(out_path, out_img)
            print(f"Saved output to {out_path}")
        else:
            print("Invalid image choice.")

    elif choice == '13':
        print("\nProcessing Zonal Sort...")
        c = input("Select image to sort (1=Red, 2=Green, 3=Blue): ").strip()
        print("Available shapes: 1=circle, 2=inverse_circle, 3=square, 4=inverse_square")
        s = input("Select shape (1-4): ").strip()
        pct = input("Select size percentage (1-100): ").strip()
        
        shape_map = {'1': 'circle', '2': 'inverse_circle', '3': 'square', '4': 'inverse_square'}
        shape = shape_map.get(s, 'circle')
        
        if c in img_map:
            try:
                size_pct = int(pct)
                out_img = composite_zonal_sort(img_map[c], shape=shape, size_pct=size_pct)
                out_path = f"{args.output}_mode13_ZonalSort_{shape}_{size_pct}pct_{img_names[c]}.png"
                cv2.imwrite(out_path, out_img)
                print(f"Saved output to {out_path}")
            except ValueError:
                print("Invalid size percentage.")
        else:
            print("Invalid image choice.")

    elif choice == '14':
        print("\nProcessing Contrast Flips & Compounds...")
        print("1. Standard Flip")
        print("2. Chromatic Tear")
        print("3. Cross-Hatch Glitch")
        print("4. Ghost Echo")
        print("5. Edge Bitwise Glitch")
        submode = input("Select submode (1-5): ").strip()

        t = input("Contrast threshold (0-255, default 30): ").strip()
        w = input("Mirror window size in pixels (leave blank for dynamic): ").strip()
        try:
            threshold = int(t)
        except:
            threshold = 30
            
        try:
            window = int(w)
        except:
            window = max(3, min(img_r.shape[:2]) // 50)

        if submode == '2':
            out_img = composite_chromatic_tear(img_r, img_g, img_b, threshold=threshold, window=window)
            cv2.imwrite(f"{args.output}_mode14_ChromaticTear.png", out_img)
            print("Saved output.")
        else:
            c = input("Select base image (1=Red, 2=Green, 3=Blue): ").strip()
            if c not in img_map:
                print("Invalid image choice.")
                return

            if submode == '3':
                out_img = composite_cross_hatch(img_map[c], threshold=threshold, window=window)
                cv2.imwrite(f"{args.output}_mode14_CrossHatch_{img_names[c]}.png", out_img)
                print("Saved output.")
            else:
                d = input("Direction (1=horizontal, 2=vertical): ").strip()
                direction = 'horizontal' if d == '1' else 'vertical'

                if submode == '1':
                    out_img = composite_contrast_flips(img_map[c], direction=direction, threshold=threshold, window=window)
                    cv2.imwrite(f"{args.output}_mode14_StandardFlip_{direction}_{img_names[c]}.png", out_img)
                    print("Saved output.")
                elif submode == '4':
                    op_pct = input("Ghost Echo opacity percentage (e.g. 40): ").strip()
                    try: opacity_pct = int(op_pct)
                    except: opacity_pct = 40
                    out_img = composite_ghost_echo(img_map[c], direction=direction, threshold=threshold, window=window, opacity_pct=opacity_pct)
                    cv2.imwrite(f"{args.output}_mode14_GhostEcho_{direction}_{opacity_pct}pct_{img_names[c]}.png", out_img)
                    print("Saved output.")
                elif submode == '5':
                    op = input("Bitwise operator (XOR, AND, OR, NAND, XAND, NOR): ").strip().upper()
                    if op not in ['XOR', 'AND', 'OR', 'NAND', 'XAND', 'NOR']: op = 'XOR'
                    out_img = composite_edge_bitwise(img_map[c], direction=direction, threshold=threshold, window=window, operator=op)
                    cv2.imwrite(f"{args.output}_mode14_EdgeBitwise_{op}_{direction}_{img_names[c]}.png", out_img)
                    print("Saved output.")

    elif choice == '15':
        print("\nProcessing Neutral Isolation...")
        c = input("Select image to isolate (1=Red, 2=Green, 3=Blue): ").strip()
        t = input("Bandpass threshold percentage (e.g. 15): ").strip()
        
        if c in img_map:
            try:
                threshold_pct = int(t)
                no_neutrals, only_neutrals = composite_neutral_isolation(img_map[c], threshold_pct=threshold_pct)
                cv2.imwrite(f"{args.output}_mode15_NeutralIso_NoNeutrals_{img_names[c]}.png", no_neutrals)
                cv2.imwrite(f"{args.output}_mode15_NeutralIso_OnlyNeutrals_{img_names[c]}.png", only_neutrals)
                print(f"Saved outputs with prefix {args.output}_mode15")
            except ValueError:
                print("Invalid numerical input.")
        else:
            print("Invalid image choice.")

    elif choice == '16':
        print("\nProcessing Channel Quantization...")
        r_lvl = input("Red Channel Level (Low, Mid, High): ").strip().capitalize()
        g_lvl = input("Green Channel Level (Low, Mid, High): ").strip().capitalize()
        b_lvl = input("Blue Channel Level (Low, Mid, High): ").strip().capitalize()
        mapping = {'R': r_lvl, 'G': g_lvl, 'B': b_lvl}
        out_img = composite_channel_quantization(img_r, img_g, img_b, mapping)
        cv2.imwrite(f"{args.output}_mode16_Quantize_R-{r_lvl}_G-{g_lvl}_B-{b_lvl}.png", out_img)
        print("Saved output.")

    elif choice == '17':
        print("\nProcessing Asymmetric Compression...")
        c = input("Which channel to compress? (R, G, B): ").strip().upper()
        if c in ['R', 'G', 'B']:
            out_img = composite_asymmetric_compression(img_r, img_g, img_b, target_channel=c, quality=5)
            cv2.imwrite(f"{args.output}_mode17_DataMosh_Crushed{c}.png", out_img)
            print("Saved output.")
        else:
            print("Invalid channel choice.")

    elif choice == '18':
        print("\nProcessing Edge-Detection Masks...")
        c = input("Which channel drives the edges? (R, G, B): ").strip().upper()
        if c in ['R', 'G', 'B']:
            k = input("Keep edges or toss edges? (K/T): ").strip().upper()
            keep = k == 'K'
            out_img = composite_edge_masks(img_r, img_g, img_b, edge_driver=c, keep_edges=keep)
            suffix = "KeepEdges" if keep else "TossEdges"
            cv2.imwrite(f"{args.output}_mode18_EdgeMasks_Driver{c}_{suffix}.png", out_img)
            print("Saved output.")
        else:
            print("Invalid channel choice.")

    elif choice == '19':
        print("\nProcessing Frequency Inversion...")
        c = input("Which channel gets its textures inverted? (R, G, B): ").strip().upper()
        if c in ['R', 'G', 'B']:
            out_img = composite_frequency_inversion(img_r, img_g, img_b, target_channel=c)
            cv2.imwrite(f"{args.output}_mode19_FreqInvert_{c}.png", out_img)
            print("Saved output.")
        else:
            print("Invalid channel choice.")

if __name__ == "__main__":
    main()
