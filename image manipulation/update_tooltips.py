import os
import glob
import ast

COMMON_DESCS = {
    'direction': "The axis along which to apply the effect.",
    'threshold': "Cutoff value for the effect intensity.",
    'threshold_pct': "Cutoff threshold as a percentage.",
    'window': "Size of the local neighborhood or kernel.",
    'img_source': "Which channel's image to use as the source.",
    'img_1_source': "First image source for the operation.",
    'img_2_source': "Second image source for the operation.",
    'img_nir_source': "Near-Infrared (NIR) image source.",
    'img_red_source': "Red channel image source.",
    'img_green_source': "Green channel image source.",
    'img_ir_source': "Infrared image source.",
    'img_target_source': "Target image to process.",
    'size_pct': "Size of the effect region as a percentage of the image.",
    'left_offset_pct': "Horizontal offset of the shape from the left edge (0-100%).",
    'top_offset_pct': "Vertical offset of the shape from the top edge (0-100%).",
    'shape': "The geometric shape of the region to apply the effect.",
    'operator': "The logical operation to apply.",
    'opacity_pct': "Opacity of the effect layer (0-100%).",
    'colormap': "Apply a false-color colormap to the result.",
    'quality': "Compression quality (1-100). Lower is more compressed/glitchy.",
    'target_channel': "The specific color channel to modify.",
    'edge_driver': "The channel used to detect and drive the edges.",
    'keep_edges': "If checked, preserves the original edges from the driver channel.",
    'map_0': "Mapping for the first component.",
    'map_1': "Mapping for the second component.",
    'map_2': "Mapping for the third component.",
    'map_R': "Quantization mapping for the Red channel.",
    'map_G': "Quantization mapping for the Green channel.",
    'map_B': "Quantization mapping for the Blue channel.",
    'hf_img_choice': "Image source for the High Frequency (details) layer.",
    'mf_img_choice': "Image source for the Mid Frequency layer.",
    'lf_img_choice': "Image source for the Low Frequency (base) layer.",
}

missing_params = set()

for filepath in glob.glob('modes/*.py'):
    if filepath.endswith('__init__.py'):
        continue
        
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    for i, line in enumerate(lines):
        if line.startswith('PARAMETERS = '):
            param_str = line.split('=', 1)[1].strip()
            params = ast.literal_eval(param_str)
            
            new_params = []
            for p in params:
                p_list = list(p)
                name = p_list[0]
                desc = COMMON_DESCS.get(name)
                if not desc:
                    desc = "MISSING DESCRIPTION"
                    missing_params.add(name)
                
                if len(p_list) == 3:
                    p_list.append(desc)
                elif len(p_list) == 4:
                    p_list[3] = desc
                    
                new_params.append(tuple(p_list))
                
            lines[i] = f"PARAMETERS = {repr(new_params)}\n"
            break
            
    with open(filepath, 'w') as f:
        f.writelines(lines)

if missing_params:
    print("MISSING DESCRIPTIONS FOR:", missing_params)
else:
    print("All parameters updated successfully with known descriptions.")
