import re

with open('vapor_ui.py', 'r') as f:
    content = f.read()

# We need to change the modes array to include 'source' types in the parameters
# and remove the static req_channels logic in favor of dynamic.

# First, let's just do a big replace on the modes list.
new_modes = """        self.modes = [
            ("Direct RGB", compositor.composite_direct_rgb, ['R', 'G', 'B'], []),
            ("Bayer", compositor.composite_bayer, ['R', 'G', 'B'], []),
            ("Luma Chroma", compositor.composite_luma_chroma, ['R', 'G', 'B'], []),
            ("Frequency Separation", compositor.composite_frequency_separation, ['R', 'G', 'B'], [
                ('hf_img_choice', 'combo', ['R', 'G', 'B']),
                ('mf_img_choice', 'combo', ['R', 'G', 'B']),
                ('lf_img_choice', 'combo', ['R', 'G', 'B'])
            ]),
            ("False Color", compositor.composite_false_color, ['R', 'G', 'B'], []),
            ("Bitwise Glitch", compositor.composite_bitwise_glitch, ['dynamic'], [
                ('img_1_source', 'source', 'R'),
                ('img_2_source', 'source', 'G'),
                ('operator', 'combo', ['AND', 'OR', 'XOR'])
            ]),
            ("Threshold Mask", compositor.composite_threshold_mask, ['R', 'G', 'B'], []),
            ("NDVI", compositor.composite_ndvi, ['dynamic'], [
                ('img_nir_source', 'source', 'R'),
                ('img_red_source', 'source', 'G'),
                ('colormap', 'check', False)
            ]),
            ("Thermal", compositor.composite_thermal, ['dynamic'], [
                ('img_target_source', 'source', 'R')
            ]),
            ("Aerochrome", compositor.composite_aerochrome, ['dynamic'], [
                ('img_ir_source', 'source', 'R'),
                ('img_red_source', 'source', 'G'),
                ('img_green_source', 'source', 'B')
            ]),
            ("PCA", compositor.composite_pca, ['R', 'G', 'B'], [
                ('map_0', 'combo', ['0', '1', '2']),
                ('map_1', 'combo', ['0', '1', '2']),
                ('map_2', 'combo', ['0', '1', '2']),
            ]),
            ("Pixel Sort", compositor.composite_pixel_sort, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('direction', 'combo', ['vertical', 'horizontal'])
            ]),
            ("Zonal Sort", compositor.composite_zonal_sort, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('shape', 'combo', ['circle', 'inverse_circle', 'square', 'inverse_square']),
                ('size_pct', 'spin', (10, 100, 50)),
                ('direction', 'combo', ['vertical', 'horizontal'])
            ]),
            ("Contrast Flips", compositor.composite_contrast_flips, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('direction', 'combo', ['horizontal', 'vertical']),
                ('threshold', 'spin', (0, 255, 30)),
                ('window', 'spin', (1, 20, 3))
            ]),
            ("Chromatic Tear", compositor.composite_chromatic_tear, ['R', 'G', 'B'], [
                ('threshold', 'spin', (0, 255, 30)),
                ('window', 'spin', (1, 20, 3))
            ]),
            ("Cross Hatch", compositor.composite_cross_hatch, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('threshold', 'spin', (0, 255, 30)),
                ('window', 'spin', (1, 20, 3))
            ]),
            ("Ghost Echo", compositor.composite_ghost_echo, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('direction', 'combo', ['horizontal', 'vertical']),
                ('threshold', 'spin', (0, 255, 30)),
                ('window', 'spin', (1, 20, 3)),
                ('opacity_pct', 'spin', (0, 100, 40))
            ]),
            ("Edge Bitwise", compositor.composite_edge_bitwise, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('direction', 'combo', ['horizontal', 'vertical']),
                ('threshold', 'spin', (0, 255, 30)),
                ('window', 'spin', (1, 20, 3)),
                ('operator', 'combo', ['AND', 'OR', 'XOR'])
            ]),
            ("Neutral Isolation", compositor.composite_neutral_isolation, ['dynamic'], [
                ('img_source', 'source', 'R'),
                ('threshold_pct', 'spin', (0, 100, 15))
            ]),
            ("Channel Quant", compositor.composite_channel_quantization, ['R', 'G', 'B'], [
                ('map_0', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']),
                ('map_1', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']),
                ('map_2', 'combo', ['0', '1', '2', '3', '4', '5', '6', '7']),
            ]),
            ("Asymmetric Comp", compositor.composite_asymmetric_compression, ['R', 'G', 'B'], [
                ('target_channel', 'combo', ['R', 'G', 'B']),
                ('quality', 'spin', (1, 100, 5))
            ]),
            ("Edge Masks", compositor.composite_edge_masks, ['R', 'G', 'B'], [
                ('edge_driver', 'combo', ['R', 'G', 'B']),
                ('keep_edges', 'check', True)
            ]),
            ("Freq Inversion", compositor.composite_frequency_inversion, ['R', 'G', 'B'], [
                ('target_channel', 'combo', ['R', 'G', 'B'])
            ])
        ]"""

# Replace the modes definition
content = re.sub(r'        self\.modes = \[.*?\]\n', new_modes + '\n', content, flags=re.DOTALL)

# Now we need to update on_mode_changed, check_auto_process, and process_image
# We will use simple replace for these functions

content = content.replace("    def on_mode_changed(self, row):", """    def get_dynamic_req_channels(self):
        row = self.mode_list.currentRow()
        if row < 0: return []
        mode_data = self.modes[row]
        if mode_data[2] != ['dynamic']:
            return mode_data[2]
            
        # Extract from 'source' type widgets
        req = []
        for i in range(self.options_form.count()):
            item = self.options_form.itemAt(i)
            widget = item.widget()
            if widget and widget.objectName().endswith('_source'):
                req.append(widget.currentText())
        return req

    def update_active_placeholders(self):
        req_channels = self.get_dynamic_req_channels()
        self.img_r.set_active('R' in req_channels)
        self.img_g.set_active('G' in req_channels)
        self.img_b.set_active('B' in req_channels)

    def on_mode_changed(self, row):""")

on_mode_changed_end = """        # Update image placeholders
        req_channels = mode_data[2]
        self.img_r.set_active('R' in req_channels)
        self.img_g.set_active('G' in req_channels)
        self.img_b.set_active('B' in req_channels)
        
        # Check auto process whenever mode changes
        self.check_auto_process()"""

new_on_mode_changed_end = """                elif ptype == 'source':
                    cb = QComboBox()
                    cb.addItems(['R', 'G', 'B'])
                    cb.setCurrentText(p[2])
                    cb.setObjectName(name)
                    cb.currentTextChanged.connect(lambda text: self.update_active_placeholders())
                    cb.currentTextChanged.connect(lambda text: self.check_auto_process())
                    self.options_form.addRow(name, cb)
                    
        self.update_active_placeholders()
        self.check_auto_process()"""

content = content.replace(on_mode_changed_end, new_on_mode_changed_end)

check_auto_process_old = """    def check_auto_process(self):
        row = self.mode_list.currentRow()
        if row < 0: return
        mode_data = self.modes[row]
        req_channels = mode_data[2]
        
        # Check if all required channels have images loaded
        for ch in req_channels:
            if self.images[ch] is None:
                return
        
        # If we have all required images, process automatically
        self.process_image()"""

check_auto_process_new = """    def check_auto_process(self):
        row = self.mode_list.currentRow()
        if row < 0: return
        
        req_channels = self.get_dynamic_req_channels()
        for ch in req_channels:
            if self.images[ch] is None:
                return
        
        self.process_image()"""

content = content.replace(check_auto_process_old, check_auto_process_new)

process_image_old = """    def process_image(self):
        row = self.mode_list.currentRow()
        if row < 0: return
        mode_data = self.modes[row]
        func = mode_data[1]
        req_channels = mode_data[2]
        
        imgs_to_use = []
        for ch in req_channels:
            if self.images[ch] is None:
                self.result_label.setText(f"Missing Image: {ch}")
                return
            imgs_to_use.append(self.images[ch])"""

process_image_new = """    def process_image(self):
        row = self.mode_list.currentRow()
        if row < 0: return
        mode_data = self.modes[row]
        func = mode_data[1]
        
        # Reconstruct imgs_to_use from dynamic sources or static
        imgs_to_use = []
        if mode_data[2] == ['dynamic']:
            # Pull directly from widgets in order of parameters
            for p in mode_data[3]:
                if p[1] == 'source':
                    widget = self.options_form.findChild(QComboBox, p[0])
                    if widget:
                        ch = widget.currentText()
                        if self.images[ch] is None:
                            self.result_label.setText(f"Missing Image: {ch}")
                            return
                        imgs_to_use.append(self.images[ch])
        else:
            for ch in mode_data[2]:
                if self.images[ch] is None:
                    self.result_label.setText(f"Missing Image: {ch}")
                    return
                imgs_to_use.append(self.images[ch])"""

content = content.replace(process_image_old, process_image_new)

with open('vapor_ui.py', 'w') as f:
    f.write(content)

