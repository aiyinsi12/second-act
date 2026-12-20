"""Prefer the installed Windows C++ runtime before Arrow/ONNX load DLLs."""
import os

_handles = []


def prepare_windows_runtime():
    if os.name != 'nt' or _handles:
        return
    import ctypes
    try:
        # LOAD_LIBRARY_SEARCH_SYSTEM32 avoids Arrow's bundled older MSVCP140.
        # Keep handles alive; do not alter third-party files or the system PATH.
        for name in ('msvcp140.dll', 'vcruntime140_1.dll'):
            _handles.append(ctypes.WinDLL(name, winmode=0x00000800))
    except OSError as error:
        raise RuntimeError('请安装 Microsoft Visual C++ 2015–2022 x64 运行库后再启动后端。') from error
