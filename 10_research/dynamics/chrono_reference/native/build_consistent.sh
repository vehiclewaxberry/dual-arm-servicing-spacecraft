#!/usr/bin/env bash
# Build a private CPU-only PyChrono and the matching hinge load. Nothing is installed.
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "usage: bash build_consistent.sh PATCHED_SOURCE EIGEN_PREFIX BUILD_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
eigen=$(realpath "$2")
out=$(realpath -m "$3")
py=$(command -v python)
base=$("$py" -c 'import sys; print(sys.base_prefix)')
version=$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
include=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
lib=$("$py" -c 'import sysconfig as s, os; print(os.path.join(s.get_config_var("LIBDIR"),s.get_config_var("LDLIBRARY")))')
(
    cd "$src/src/chrono/fea"
    sha256sum -c <<'HASH'
0b79615f8e71783a27b67cb898b1181b3d749d78ff1d00b0389755ec6f22cc7f  ChElementShellANCF_3423.cpp
7d74372e4ebfa79d4d61aaca023230dee36547e71c552b04bad3599eff549e0a  ChElementShellANCF_3423.h
HASH
)
test -f "$eigen/include/eigen3/Eigen/Core"
test -f "$include/Python.h"
test -f "$lib"
cmake -G Ninja -B "$out" -S "$src" \
    -DCMAKE_DISABLE_FIND_PACKAGE_Thrust=ON -DCMAKE_CUDA_COMPILER=NOTFOUND \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$out/unused" \
    -DCH_ENABLE_MODULE_PYTHON:BOOL=ON -DCH_ENABLE_MODULE_VEHICLE:BOOL=OFF \
    -DCH_ENABLE_MODULE_IRRLICHT:BOOL=OFF -DCH_ENABLE_MODULE_MATLAB:BOOL=OFF \
    -DBUILD_DEMOS:BOOL=OFF -DBUILD_TESTING:BOOL=OFF -DCH_ENABLE_OPENMP=ON \
    -DCH_USE_SIMD=OFF -DCH_CONDA_INSTALL=ON -DCH_INSTALL_PYTHON_PACKAGE="lib/python$version/site-packages" \
    -DCH_PYCHRONO_DATA_PATH:PATH=data -DCH_PYCHRONO_SHADER_PATH:PATH=shader \
    -DEigen3_DIR:PATH="$eigen/share/eigen3/cmake" -DEIGEN3_INCLUDE_DIR:PATH="$eigen/include/eigen3" \
    -DPython3_EXECUTABLE="$py" -DPython3_ROOT_DIR="$base" -DPython_EXECUTABLE="$py" \
    -DPython3_LIBRARY="$lib" -DPython3_INCLUDE_DIR="$include" \
    -DCMAKE_CXX_FLAGS_RELEASE='-O2 -DNDEBUG -g0' -DCMAKE_C_FLAGS_RELEASE='-O2 -DNDEBUG -g0'
cmake --build "$out" -j "${JOBS:-4}" --target _core.so _fea.so
"$py" -B "$here/build.py" --prefix "$out" --eigen "$eigen/include/eigen3" --source "$src" --output "$out/bin"
PYTHONPATH="$out/bin" LD_LIBRARY_PATH="$out/lib:${LD_LIBRARY_PATH:-}" "$py" -B - <<'PY'
import pychrono.fea as fea
import s29loads
element = fea.ChElementShellANCF_3423()
assert not element.GetConsistentEAS()
element.SetConsistentEAS(True)
assert element.GetConsistentEAS()
print(fea.__file__, s29loads.__file__)
PY
