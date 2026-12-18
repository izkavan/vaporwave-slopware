import os
import re

# Read compositor.py
with open('compositor.py', 'r') as f:
    comp_content = f.read()

# Create modes directory
os.makedirs('modes', exist_ok=True)
with open('modes/__init__.py', 'w') as f:
    f.write("")

modes_list = [
    ("Direct RGB", "composite_direct_rgb", ['R', 'G', 'B'], []),
    ("Bayer", "composite_bayer", ['R', 'G', 'B'], []),
    ("Luma Chroma", "composite_luma_chroma", ['R', 'G', 'B'], []),
    ("Frequency Separation", "composite_frequency_separation", ['R', 'G', 'B'], [
        ('hf_img_choice', 'combo', ['R', 'G', 'B']),
        ('mf_img_choice', 'combo', ['R', 'G', 'B']),
        ('lf_img_choice', 'combo', ['R', 'G', 'B'])
    ]),
    ("False Color", "composite_false_color", ['R', 'G', 'B'], []),
    ("Bitwise Glitch", "composite_bitwise_glitch", ['dynamic'], [
        ('img_1_source', 'source', 'R'),
        ('img_2_source', 'source', 'G'),
        ('operator', 'combo', ['AND', 'OR', 'XOR'])
    ]),
    ("Threshold Mask", "composite_threshold_mask", ['R', 'G', 'B'], []),
    ("NDVI", "composite_ndvi", ['dynamic'], [
        ('img_nir_source', 'source', 'R'),
        ('img_red_source', 'source', 'G'),
        ('colormap', 'check', False)
    ]),
    ("Thermal", "composite_thermal", ['dynamic'], [
        ('img_target_source', 'source', 'R')
    ]),
    ("Aerochrome", "composite_aerochrome", ['dynamic'], [
        ('img_ir_source', 'source', 'R'),
        ('img_red_source', 'source', 'G'),
        ('img_green_source', 'source', 'B')
    ]),
    ("PCA", "composite_pca", ['R', 'G', 'B'], [
        ('map_0', 'combo', ['0', '1', '2']),
        ('map_1', 'combo', ['0', '1', '2']),
        ('map_2', 'combo', ['0', '1', '2']),
    ]),
    ("Pixel Sort", "composite_pixel_sort", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('direction', 'combo', ['vertical', 'horizontal'])
    ]),
    ("Zonal Sort", "composite_zonal_sort", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('shape', 'combo', ['circle', 'inverse_circle', 'square', 'inverse_square']),
        ('size_pct', 'spin', (10, 100, 50)),
        ('direction', 'combo', ['vertical', 'horizontal'])
    ]),
    ("Contrast Flips", "composite_contrast_flips", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('direction', 'combo', ['horizontal', 'vertical']),
        ('threshold', 'spin', (0, 255, 30)),
        ('window', 'spin', (1, 20, 3))
    ]),
    ("Chromatic Tear", "composite_chromatic_tear", ['R', 'G', 'B'], [
        ('threshold', 'spin', (0, 255, 30)),
        ('window', 'spin', (1, 20, 3))
    ]),
    ("Cross Hatch", "composite_cross_hatch", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('threshold', 'spin', (0, 255, 30)),
        ('window', 'spin', (1, 20, 3))
    ]),
    ("Ghost Echo", "composite_ghost_echo", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('direction', 'combo', ['horizontal', 'vertical']),
        ('threshold', 'spin', (0, 255, 30)),
        ('window', 'spin', (1, 20, 3)),
        ('opacity_pct', 'spin', (0, 100, 40))
    ]),
    ("Edge Bitwise", "composite_edge_bitwise", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('direction', 'combo', ['horizontal', 'vertical']),
        ('threshold', 'spin', (0, 255, 30)),
        ('window', 'spin', (1, 20, 3)),
        ('operator', 'combo', ['AND', 'OR', 'XOR'])
    ]),
    ("Neutral Isolation", "composite_neutral_isolation", ['dynamic'], [
        ('img_source', 'source', 'R'),
        ('threshold_pct', 'spin', (0, 100, 15))
    ]),
    ("Channel Quant", "composite_channel_quantization", ['R', 'G', 'B'], [
        ('map_0', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']),
        ('map_1', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']),
        ('map_2', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']),
    ]),
    ("Asymmetric Comp", "composite_asymmetric_compression", ['R', 'G', 'B'], [
        ('target_channel', 'combo', ['R', 'G', 'B']),
        ('quality', 'spin', (1, 100, 5))
    ]),
    ("Edge Masks", "composite_edge_masks", ['R', 'G', 'B'], [
        ('edge_driver', 'combo', ['R', 'G', 'B']),
        ('keep_edges', 'check', True)
    ]),
    ("Freq Inversion", "composite_frequency_inversion", ['R', 'G', 'B'], [
        ('target_channel', 'combo', ['R', 'G', 'B'])
    ])
]

def extract_function(name):
    # Matches the function definition and all its indented lines
    pattern = rf'^def {name}\(.*?\):\n(?:(?:    |\t).*?\n)*'
    m = re.search(pattern, comp_content, re.MULTILINE)
    if m:
        return m.group(0)
    return None

def camel_to_snake(name):
    name = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', name)
    return re.sub('([a-z0-9])([A-Z])', r'\1_\2', name).lower().replace(' ', '_')

for mode in modes_list:
    name, func_name, req_channels, params = mode
    
    func_code = extract_function(func_name)
    if not func_code:
        print(f"Could not find function {func_name} in compositor.py")
        continue
    
    file_name = camel_to_snake(name) + '.py'
    file_path = os.path.join('modes', file_name)
    
    with open(file_path, 'w') as f:
        f.write("import cv2\n")
        f.write("import numpy as np\n\n")
        
        f.write(f'NAME = "{name}"\n')
        f.write(f'REQUIRED_CHANNELS = {req_channels}\n')
        f.write(f'PARAMETERS = {params}\n\n')
        
        func_code = re.sub(rf'^def {func_name}\(', 'def process(', func_code, count=1)
        f.write(func_code)

print("Successfully created mode plugins!")

align_code = extract_function('align_images')
if align_code:
    with open('utils.py', 'w') as f:
        f.write("import cv2\nimport numpy as np\n\n")
        f.write(align_code)
    print("Extracted utils.py")
