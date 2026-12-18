# Image Compositor: Advanced Glitch & Multispectral Tool

This tool is designed to take three input images (typically representing Red, Green, and Blue channels, or different multispectral sensor data like Infrared) and process them through 15 distinct algorithms. It is capable of everything from basic RGB mapping to advanced NASA-style statistical variance tracking.

## Usage
### Compositor (Images)
Activate the virtual environment and run the script via CLI:
```bash
source venv/bin/activate
python compositor.py path/to/red.jpg path/to/green.jpg path/to/blue.jpg --output my_batch
```

### Temporal Glitcher (Video)
Creates RGB motion trails by extracting consecutive frames from a video.
```bash
source venv/bin/activate
cd video_to_image
python temporal_glitcher.py input_video.mp4 --output temporal_glitch
```
*   **Automatic Chapters:** By default, it automatically slices the video into 5 even chapters (10%, 30%, 50%, 70%, 90% duration marks) and generates a glitch for each.
*   `--time`: Use this flag to target a specific timestamp manually. The expected format is a **float representing seconds** (e.g., `--time 2.5` for 2.5 seconds or `--time 14.7` for 14.7 seconds).

### Flags (Compositor)
*   `--strict-channels`: Blindly zeroes out all non-relevant color channels in the input images before processing (e.g., deletes Green and Blue data from the "Red" image).
*   `--blend-channels`: Converts the full-color input images into perceptual grayscale (luminance) before processing. This mathematically blends the *perceived brightness* of your source assets rather than cross-contaminating their hues.

### Mode 0: Bulk Export
When prompted, entering `0` will automatically run all modes and permutations simultaneously, generating over 50 unique images covering every variation of glitch art, color splitting, and multispectral analysis.

---

## Processing Modes

1.  **Direct RGB Mapping:** Combines the R channel of image 1, G channel of image 2, and B channel of image 3.
2.  **Bayer Matrix Inference:** Simulates a camera sensor's RGGB Bayer array, outputting both the mosaiced grid and the demosaiced final image.
3.  **Luma/Chroma Split:** Converts images to LAB color space, stealing Luminance from one image and color from another.
4.  **Frequency Separation:** Splits images into high and low frequencies (textures vs. base colors) and merges them.
5.  **False Color:** Mathematically shifts wavelengths to simulate synthetic colors.
6.  **Bitwise Glitch:** Uses logical `AND`, `OR`, `XOR` operators to smash pixel data together.
7.  **Threshold Masking:** Uses the luminance of one image to create a hard mask between the other two.
8.  **NDVI (Vegetation Index):** Calculates `(NIR - Red) / (NIR + Red)`. Outputs both a raw grayscale map and a false-color neon green/brown map.
9.  **Thermal LUT:** Applies an `INFERNO` color map to the luminance data of an image.
10. **Aerochrome Composite:** A hardcoded Kodak Aerochrome emulation (IR -> Red, Red -> Green, Green -> Blue) with saturation boosts.
11. **PCA (Principal Component Analysis):** Flattens images, calculates the covariance matrix, and extracts the 3 main "Principal Components" that dictate variance in the scene.
12. **Pixel Sorting:** Sorts pixels in columns based on dominant color (Red top, Green mid, Blue bottom), tie-breaking by brightness.
13. **Zonal Sorting:** Applies pixel sorting only within specific geometric masks (circles, squares).
14. **Contrast Flips (Data Bending):** Scans for sharp jumps in luminance and reverses the pixel array at the boundary. Includes sub-modes for **Chromatic Tearing** (splitting the flips across RGB channels), **Cross-Hatching**, **Ghost Echoes** (opacity blending), and **Edge Bitwise** operators (XOR, AND, etc.).
15. **Neutral Isolation:** A strict luminance bandpass filter that crushes or isolates midtones.
16. **Channel Quantization:** Mis-matches bit depth across channels (e.g. crushing Red to 1-bit, Green to 4-bit, Blue to 8-bit) creating surreal posterized chunking.
17. **Asymmetric Compression (Data Moshing):** Forces a single channel through heavy JPEG compression to introduce macro-blocking artifacts while leaving the other channels high-res.
18. **Edge-Detection Masks:** Runs Canny edge-detection on a single channel and uses the wireframe outline to punch holes (either keeping or tossing the edges) in the other channels.
19. **Frequency Inversion:** Extracts the high-frequency micro-textures of a specific channel and mathematically inverts them, making details glow like a negative while macro-colors remain normal.

---

## Multispectral Theory: Why Mode 10 looks worse than PCA

You might notice that **Mode 10 (Aerochrome)** sometimes looks muddy or fails to achieve the famous vibrant pink/red foliage of Kodak film, whereas modes like **Mode 11 (PCA)** or **Mode 6 (Bitwise OR)** achieve the look perfectly. This highlights the difference between mimicking a *chemical process* versus mimicking *statistical variance*.

### The Problem with Mode 10
Mode 10 mimics the literal physical layers of Kodak Aerochrome film by mapping the Infrared image's intensity to Red, Visible Red to Green, and Visible Green to Blue. 
However, this assumes your input images are perfectly clean, narrow-band scientific data. Because consumer camera sensors are messy, there is "crosstalk" (visible light leaks into the IR sensor, or vice versa). Mode 10 blindly copies that contaminated data, resulting in muddy colors.

### Why PCA (Mode 11) Excels
True infrared photography looks amazing because foliage reflects massive amounts of IR light but absorbs visible light. **PCA (Principal Component Analysis)** mathematically hunts for the *differences* between your images. Because foliage is the main thing that changes drastically between your IR and Visible photos, PCA naturally extracts the foliage into its own isolated "Principal Component" (like PC3). When you map that isolated component to the Red channel, you get a flawless, mathematically pure Aerochrome effect. PCA forces the extraction of the variance in your scene.

### Why Bitwise OR (Mode 6) Excels
The `OR` operator looks at a pixel in the Red (IR) image and the Blue image, and keeps whichever value is higher. Since foliage glows incredibly bright in infrared, the `OR` operation guarantees that the foliage completely overpowers the visible spectrum data, resulting in those surreal, popping pinks/magentas.

### Why Luma/Chroma Split (Mode 3) Excels
By taking the luminosity (texture/brightness) from one sensor and the color data from another, you bypass the crosstalk problem entirely. The intense brightness of the IR foliage gets forcibly painted by the color of the other channels, creating a highly synthetic but visually striking false-color image.
