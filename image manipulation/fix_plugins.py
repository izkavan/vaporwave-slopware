import os
import re

# Fix vapor_ui.py mapping logic and kwargs issue
with open('vapor_ui.py', 'r') as f:
    content = f.read()
    
# Remove mapping_vals logic from get_param_values
content = content.replace("        # We need to map PCA or Channel Quant mapping specially if they exist\n        mapping_vals = []\n", "")
content = content.replace("                    if name.startswith('map_'):\n                        mapping_vals.append(val)\n                    else:\n                        kwargs[name] = val", "                    kwargs[name] = val")
content = content.replace("        if mapping_vals:\n            kwargs['mapping'] = mapping_vals", "")

with open('vapor_ui.py', 'w') as f:
    f.write(content)

# Fix Channel Quant plugin
with open('modes/channel__quant.py', 'r') as f:
    cq = f.read()
cq = cq.replace("PARAMETERS = [('map_0', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']), ('map_1', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']), ('map_2', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7'])]",
               "PARAMETERS = [('map_R', 'combo', ['High', 'Mid', 'Low']), ('map_G', 'combo', ['High', 'Mid', 'Low']), ('map_B', 'combo', ['High', 'Mid', 'Low'])]")
cq = cq.replace("def process(img_r, img_g, img_b, mapping):", "def process(img_r, img_g, img_b, map_R='High', map_G='High', map_B='High'):")
cq = cq.replace("mapping.get('R', 'High')", "map_R")
cq = cq.replace("mapping.get('G', 'High')", "map_G")
cq = cq.replace("mapping.get('B', 'High')", "map_B")
with open('modes/channel__quant.py', 'w') as f:
    f.write(cq)

# Fix PCA plugin (which actually uses the map_0, map_1, map_2 list)
with open('modes/pca.py', 'r') as f:
    pca = f.read()
pca = pca.replace("def process(img_r, img_g, img_b, mapping):", "def process(img_r, img_g, img_b, map_0=0, map_1=1, map_2=2):\n    mapping = [int(map_0), int(map_1), int(map_2)]")
with open('modes/pca.py', 'w') as f:
    f.write(pca)

# Fix pixel sort and zonal sort to accept direction
with open('modes/pixel__sort.py', 'r') as f:
    ps = f.read()
ps = ps.replace("def process(img):", "def process(img, direction='vertical'):")
with open('modes/pixel__sort.py', 'w') as f:
    f.write(ps)
    
with open('modes/zonal__sort.py', 'r') as f:
    zs = f.read()
zs = zs.replace("def process(img, shape='circle', size_pct=50):", "def process(img, shape='circle', size_pct=50, direction='vertical'):")
with open('modes/zonal__sort.py', 'w') as f:
    f.write(zs)

# Add missing imports for contrast_flips in dependent plugins
dependents = ['chromatic__tear.py', 'cross__hatch.py', 'edge__bitwise.py', 'ghost__echo.py']
for dep in dependents:
    if os.path.exists('modes/' + dep):
        with open('modes/' + dep, 'r') as f:
            code = f.read()
        code = code.replace("import numpy as np", "import numpy as np\nfrom modes.contrast__flips import process as composite_contrast_flips")
        with open('modes/' + dep, 'w') as f:
            f.write(code)

print("Fixed plugin files!")
