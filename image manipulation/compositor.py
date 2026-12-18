import os
import sys
import importlib.util
import inspect
from pathlib import Path

# Load shared utilities for backwards compatibility or easy access
try:
    from utils import align_images
except ImportError:
    align_images = None

def load_plugins():
    plugins = []
    modes_dir = Path(__file__).parent / 'modes'
    
    if not modes_dir.exists():
        return plugins
        
    for file in modes_dir.glob('*.py'):
        if file.name == '__init__.py':
            continue
            
        module_name = f"modes.{file.stem}"
        spec = importlib.util.spec_from_file_location(module_name, file)
        if spec and spec.loader:
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            
            # Check if it satisfies the contract
            if hasattr(module, 'NAME') and hasattr(module, 'REQUIRED_CHANNELS') and hasattr(module, 'PARAMETERS') and hasattr(module, 'process'):
                plugins.append({
                    'name': module.NAME,
                    'func': module.process,
                    'req_channels': module.REQUIRED_CHANNELS,
                    'params': module.PARAMETERS,
                    'module': module
                })
                
    # Sort plugins alphabetically by name for consistency
    plugins.sort(key=lambda x: x['name'])
    return plugins

# CLI Backwards Compatibility
def run_all_modes(img_r, img_g, img_b, output_prefix):
    plugins = load_plugins()
    for plugin in plugins:
        # We'd have to stub missing parameters or use defaults. 
        # For simplicity in this refactor, we just print a notice for complex modes
        print(f"Skipping {plugin['name']} in run_all_modes (use UI for full features)")

def main():
    import argparse
    import cv2
    import numpy as np

    parser = argparse.ArgumentParser(description='Image Channel Compositor Plugin Runner')
    parser.add_argument('-r', '--red', required=True, help='Path to red channel image')
    parser.add_argument('-g', '--green', required=True, help='Path to green channel image')
    parser.add_argument('-b', '--blue', required=True, help='Path to blue channel image')
    parser.add_argument('-o', '--output', default='output', help='Output file prefix')
    parser.add_argument('--list-modes', action='store_true', help='List available modes')

    args = parser.parse_args()

    plugins = load_plugins()
    if args.list_modes:
        print("Available Modes:")
        for p in plugins:
            print(f" - {p['name']}")
        return

    print("Please use vapor_ui.py to interact with the modes.")

if __name__ == '__main__':
    main()
