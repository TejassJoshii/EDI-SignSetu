"""Root entrypoint for Hugging Face Spaces (Streamlit SDK) & Streamlit Community Cloud."""
import os
import runpy
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
APP_DIR = os.path.join(ROOT_DIR, "edi model")

if os.path.isdir(APP_DIR):
    os.chdir(APP_DIR)
    if APP_DIR not in sys.path:
        sys.path.insert(0, APP_DIR)

runpy.run_path(os.path.join(APP_DIR, "app.py"), run_name="__main__")
