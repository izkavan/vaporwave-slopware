with open('vapor_ui.py', 'r') as f:
    content = f.read()

# Replace QToolTip CSS
qss_append = """
QToolTip {
    background-color: #0d0417;
    color: #00ffff;
    border: 1px solid #ff00ff;
    padding: 5px;
    font-size: 12px;
}
"""
content = content.replace('VAPOR_QSS = """\n', 'VAPOR_QSS = """\n' + qss_append)

# Add logic to parse tooltip
for block in ["self.options_form.addWidget(QLabel(name))"]:
    new_block = """                lbl = QLabel(name)
                if len(p) > 3:
                    lbl.setToolTip(p[3])
                self.options_form.addWidget(lbl)"""
    content = content.replace(block, new_block)

with open('vapor_ui.py', 'w') as f:
    f.write(content)
