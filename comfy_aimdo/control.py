import os
import ctypes
import platform
from pathlib import Path
import logging

lib = None
_backend = None

def _detect_backend():
    """Detect GPU vendor and return the appropriate .so name."""
    try:
        import torch
        if hasattr(torch.version, 'hip') and torch.version.hip is not None:
            return "aimdo-hip.so"
    except ImportError:
        pass
    return "aimdo-cuda.so"

def is_amd():
    """Return True if the HIP/ROCm backend is active."""
    return _backend == "aimdo-hip.so"

def _preload_hip_runtime():
    """Load libamdhip64 with RTLD_GLOBAL so HIP symbols are available to aimdo-hip.so."""
    RTLD_GLOBAL = 0x00100
    RTLD_NOLOAD = 0x00004

    # Check if already globally loaded
    try:
        ctypes.CDLL("libamdhip64.so", mode=RTLD_NOLOAD | RTLD_GLOBAL)
        return
    except OSError:
        pass

    # Find libamdhip64.so from torch's bundled libs
    try:
        import torch
        torch_lib = Path(torch.__file__).parent / "lib" / "libamdhip64.so"
        if torch_lib.exists():
            ctypes.CDLL(str(torch_lib), mode=RTLD_GLOBAL)
            return
    except Exception:
        pass

    # Last resort: try system library
    try:
        ctypes.CDLL("libamdhip64.so", mode=RTLD_GLOBAL)
    except OSError:
        pass

def init():
    global lib, _backend

    if lib is not None:
        return True

    try:
        base_path = Path(__file__).parent.resolve()
        system = platform.system()
        if system == "Windows":
            so_name = "aimdo.dll"
        elif system == "Linux":
            so_name = _detect_backend()
        else:
            logging.info(f"comfy-aimdo os not supported {system}")
            logging.info(f"NOTE: comfy-aimdo is currently only supported for Windows and Linux")
            return False

        so_path = base_path / so_name
        # Fallback: try generic aimdo.so for backward compat
        if not so_path.exists():
            so_path = base_path / "aimdo.so"

        mode = 258 if system == "Linux" else 0

        # HIP symbols must be globally visible before loading aimdo-hip.so
        if so_name == "aimdo-hip.so":
            _preload_hip_runtime()

        lib = ctypes.CDLL(str(so_path), mode=mode)
        _backend = so_name
    except Exception as e:
        logging.info(f"comfy-aimdo failed to load: {e}")
        logging.info(f"NOTE: comfy-aimdo requires an Nvidia or AMD GPU")
        return False

    lib.get_total_vram_usage.argtypes = []
    lib.get_total_vram_usage.restype = ctypes.c_uint64

    lib.init.argtypes = [ctypes.c_int]
    lib.init.restype = ctypes.c_bool

    return True

def init_device(device_id: int):
    if lib is None:
        return False

    return lib.init(device_id)

def deinit():
    global lib
    if lib is not None:
        lib.cleanup()
    lib = None


def set_log_none(): lib.set_log_level_none()
def set_log_critical(): lib.set_log_level_critical()
def set_log_error(): lib.set_log_level_error()
def set_log_warning(): lib.set_log_level_warning()
def set_log_info(): lib.set_log_level_info()
def set_log_debug(): lib.set_log_level_debug()
def set_log_verbose(): lib.set_log_level_verbose()
def set_log_vverbose(): lib.set_log_level_vverbose()

def analyze():
    if lib is None:
        return
    lib.aimdo_analyze()

def get_total_vram_usage():
    return 0 if lib is None else lib.get_total_vram_usage()
