"""Root entry point for Streamlit Cloud deployment."""

from pathlib import Path
import sys

# Ensure src is in python path
root_dir = Path(__file__).resolve().parent
src_dir = root_dir / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from faq_validator.ui.app import main

if __name__ == "__main__":
    main()
