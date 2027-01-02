"""Build the optional hinge load against the active PyChrono 10.0.0 installation on Linux."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

HERE = Path(__file__).resolve().parent


def build(output, prefix, eigen, source=None):
    if sys.platform != 'linux':
        raise RuntimeError('目前的构建脚本仅在 Linux 上验证')
    output = output.resolve()
    prefix = prefix.resolve()
    eigen = (eigen or prefix/'include/eigen3').resolve()
    headers = [prefix, source.resolve()/'src'] if source else [prefix/'include']
    core = prefix/'lib/libChrono_core.so'
    if not (core.is_file() and (eigen/'Eigen/Core').is_file()
            and '#define CHRONO_VERSION "10.0.0"' in (headers[0]/'chrono/ChVersion.h').read_text()):
        raise RuntimeError('需要与当前 PyChrono 配套的 Chrono 10.0.0、Eigen 头文件和动态库')
    output.mkdir(parents=True, exist_ok=True)
    wrapper = output/'s29loads_wrap.cxx'
    lib = output/('_s29loads'+sysconfig.get_config_var('EXT_SUFFIX'))
    subprocess.run(['swig', '-c++', '-python', '-outdir', output, '-o', wrapper, HERE/'s29loads.i'],
                   check=True)
    cmd = shlex.split(os.environ.get('CXX', 'c++'))
    subprocess.run(cmd+['-std=c++17', '-fPIC', '-O2', '-DNDEBUG', '-shared', wrapper,
                        '-I'+str(HERE), '-I'+sysconfig.get_path('include'),
                        *['-I'+str(p) for p in headers], '-I'+str(eigen), '-L'+str(prefix/'lib'),
                        '-Wl,-rpath,'+str(prefix/'lib'), '-lChrono_core', '-o', lib], check=True)
    print(lib)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prefix', type=Path, default=Path(sys.prefix))
    parser.add_argument('--eigen', type=Path)
    parser.add_argument('--source', type=Path, help='配合未安装的 Chrono 构建目录 --prefix，指定源码根目录')
    args = parser.parse_args()
    build(args.output, args.prefix, args.eigen, args.source)
