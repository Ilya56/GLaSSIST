"""Run the HP build with the native libraries from the installed GLaSSIST."""

import os
from pathlib import Path


def run():
    """Keep the working Windows DLL directories available to wake-word detection."""
    installed = Path(os.environ["LOCALAPPDATA"]) / "GLaSSIST" / "_internal"
    with os.add_dll_directory(str(installed)), os.add_dll_directory(
        str(installed / "onnxruntime" / "capi")
    ):
        from main import main

        main()


if __name__ == "__main__":
    run()
