# About this fork

This fork attempts to add support for AMD cards. This is an experimental project as I have limited knowledge about the subject and just one Linux machine with integrated APIU with gfx1150 to test.

## Limitations

This project is outside of my comfort zone, and I was only able to test on my Ubuntu machine with a AMD Ryzen AI 9 365 w/ Radeon 880M

Comfy-aimdo comes with Windows support, and I attempted to keep that in sync with my changes, but it's untested.

## Does it work?

Yes, but I haven't tested it thoroughly yet. I added my build to my ComfyUI setup and have been using it since with dynamic vram support enabled. I also did some rudimentary benchmarks, I see minor improvements in speed, and reduced swap usage. 

## How to test yourself?

TLDR:

1. Build the python wheel.
2. Add it to your ComfyUI venv.
3. Patch ComfyUI's `main.py` to enable dynamic vram for AMD cards.

The instructions below are for Linux, expecting you have docker and a recent ComfyUI version cloned with a venv already prepared.

#### Building the wheel locally

This has been tested on Ubuntu 25.10. You need Docker. I'm just reusing my ComfyUI's venv for building, probably there is a more appropriate way. You need to have the "build" package installed.

TLDR:
```bash
bash build-linux-docker-hip           
source ../comfyui/.venv/bin/activate 
python -m build --wheel               
pip install dist/comfy_aimdo-*.whl
```

#### Patching ComfyUI

Change `main.py` around line 209, where `comfy.model_management.is_nvidia()` is validated, we also need to allow `comfy.model_management.is_amd()`

The line should look like this:

```py
+if args.enable_dynamic_vram or (enables_dynamic_vram() and (comfy.model_management.is_nvidia() or comfy.model_management.is_amd()) and not comfy.model_management.is_wsl()):
```