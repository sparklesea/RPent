#!/usr/bin/env bash
# Probe the same EGL vendor and device visibility used by the simulator.
set -euo pipefail
export __EGL_VENDOR_LIBRARY_FILENAMES="${ECC_RC_MESA_EGL_VENDOR:?}" CUDA_VISIBLE_DEVICES=
exec "${ECC_RC_VENV:?}/bin/python" - <<'PY'
import ctypes as c

egl = c.CDLL("libEGL.so.1")
egl.eglGetProcAddress.argtypes = [c.c_char_p]
egl.eglGetProcAddress.restype = c.c_void_p

def extension(name, result, *args):
    address = egl.eglGetProcAddress(name.encode())
    if not address:
        raise SystemExit(f"EGL does not provide {name}")
    return c.CFUNCTYPE(result, *args)(address)

query = extension("eglQueryDevicesEXT", c.c_uint, c.c_int, c.POINTER(c.c_void_p), c.POINTER(c.c_int))
describe = extension("eglQueryDeviceStringEXT", c.c_char_p, c.c_void_p, c.c_int)
devices, count = (c.c_void_p * 64)(), c.c_int()
if not query(len(devices), devices, c.byref(count)):
    raise SystemExit("EGL device enumeration failed")
for i in range(count.value):
    extensions = describe(devices[i], 0x3055) or b""  # EGL_EXTENSIONS
    if b"EGL_MESA_device_software" in extensions.split():
        print(i)
        break
else:
    raise SystemExit("No Mesa software EGL device found")
PY
