"""Real Windows DLL import order used by Milvus and OCR in one server."""
import os
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.name != 'nt', reason='Windows C++ runtime import order')
def test_milvus_then_ocr_keeps_system_cpp_runtime():
    script = '''
import actfrist
import pymilvus
import numpy as np
from rapidocr_onnxruntime import RapidOCR
result, _ = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)(np.full((64, 128, 3), 255, dtype=np.uint8))
assert not result
import ctypes
runtime = ctypes.WinDLL('msvcp140.dll')
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
name = ctypes.create_unicode_buffer(32768)
assert kernel.GetModuleFileNameW(runtime._handle, name, len(name))
assert '\\\\system32\\\\' in name.value.lower(), name.value
print('Milvus -> real OCR: PASS; system C++ runtime loaded')
'''
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert 'Milvus -> real OCR: PASS' in result.stdout
