import sys
import os
import ast
import json
from PyQt6.QtWidgets import QApplication

with open('vapor_ui.py', 'r') as f:
    content = f.read()

content = content.replace("func(*imgs_to_use, **kwargs)", "print('KWARGS:', kwargs); func(*imgs_to_use, **kwargs)")

with open('vapor_ui_test.py', 'w') as f:
    f.write(content)

