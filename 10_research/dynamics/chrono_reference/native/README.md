# 可选的 Chrono 10.0.0 私有构建

只供 [S29-R 长时撤载研究](../RINGDOWN.md) 使用。旧入口和原 4B2T 无须安装这份构建。不要在原环境的共享库或头文件上原地打补丁。补丁增加了类成员，会改变二进制接口，必须同时重编 Chrono、PyChrono 和铰载荷包装。

## 复现环境

测试平台为 Linux x86-64、GCC 11.4、CMake 3.31.10、Ninja、SWIG 4.2.1、Eigen 5.0.1、CPython 3.11.18、NumPy 2.4.6、SciPy 1.17.1。编译需要 Python 开发头文件及共享库。回放测试另用 MuJoCo 3.12.0。单进程采用一个数值线程。构建只启用所需的 CPU 接口，不需要显卡。下面是一种在新环境复现的方式，命令从本文件所在的 native 目录执行。

```bash
conda create -n s29-chrono-eas -c conda-forge python=3.11 eigen=5.0.1 cmake=3.31 ninja swig=4.2.1 pip
conda activate s29-chrono-eas
python -m pip install numpy==2.4.6 scipy==1.17.1 mujoco==3.12.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ref=$(cd .. && pwd)
work=$(mktemp -d)
echo "$work"
git clone --depth 1 --branch 10.0.0 https://github.com/projectchrono/chrono.git "$work/chrono"
test "$(git -C "$work/chrono" rev-parse HEAD)" = 9faf13dd8f1128dd75ed233a9627027b0422c3f7
git -C "$work/chrono" apply --check "$ref/native/consistent-eas.patch"
git -C "$work/chrono" apply "$ref/native/consistent-eas.patch"
JOBS=4 bash "$ref/native/build_consistent.sh" "$work/chrono" "$CONDA_PREFIX" "$work/build"
export PYTHONPATH="$work/build/bin"
export LD_LIBRARY_PATH="$work/build/lib:${LD_LIBRARY_PATH:-}"
cd "$ref"
python -B -c 'import pychrono as ch, pychrono.fea as fea, s29loads; print(ch.__file__, fea.__file__, s29loads.__file__); assert not fea.ChElementShellANCF_3423().GetConsistentEAS()'
python -B -m unittest -v test_hinge_damping test_ringdown test_ringdown_records
```

可用任意独立的 Eigen 安装前缀代替 `$CONDA_PREFIX`，目录内须有 `include/eigen3` 和 `share/eigen3/cmake`。脚本校验补丁后两个文件的 SHA-256，并在构建目录内生成动态库。它不执行系统安装。内存紧张时先用 `JOBS=1`。后续终端可直接恢复该构建路径及两个线程变量。

若已有兼容的私有构建，可仅重编封装。SWIG、C++ 标准库 ABI、Eigen、Python 版本和 Chrono 头文件须与加载的库匹配。

```bash
python -B native/build.py --prefix "$work/build" --source "$work/chrono" \
  --eigen "$CONDA_PREFIX/include/eigen3" --output "$work/build/bin"
```

## 两处修复的边界

上游 [ANCF 3423 内力](https://github.com/projectchrono/chrono/blob/9faf13dd8f1128dd75ed233a9627027b0422c3f7/src/chrono/fea/ChElementShellANCF_3423.cpp#L585-L647) 以增强假定应变残差范数判断是否更新内变量。固定节点状态和本试验材料时，增强应变残差对五个内变量是仿射的。原先残差低于 10⁻⁵ 就可能直接使用旧内变量，刚度却始终包含消元项。小扰动下实际内力增量和切线由此不一致。

- 单元组装前显式打开 `SetConsistentEAS(True)` 后，至少解一次原来的 5×5 方程并以更新后的内变量重算力。保留内部残差阈值，出现非有限残差或达到内迭代上限时抛错。诊断 getter 给出最近一次内力评估中各层首个和末个残差的最大值。
- [原速度和刚度装配](https://github.com/projectchrono/chrono/blob/9faf13dd8f1128dd75ed233a9627027b0422c3f7/src/chrono/fea/ChElementShellANCF_3423.cpp#L977-L1023) 的主材料项包含应变率贡献，但凝聚修正只乘刚度因子。现在同一修正乘 `Kfactor + β Rfactor`。这修复了速度导数和初态的有效切线。非零速度下对位形的全部高阶导数、其他材料与任意曲壳仍需独立验证。
- 修改仅在开关打开时生效。旧算例在该类上的开关默认为关。实际模型用单层平直矩形、ν=0、给定正交剪切模量。重新构建物理系统时需重新设置开关，未增加 Chrono 归档格式。

## 四个相对角速度端口

`hinge.hpp` 采用 `ChLoadCustomMultiple`，每翼各一份。八个刚体按 R0、H1、H2、H3 的内外侧成对列出。每对的局部 Z 轴由转动副保持重合。令 B 取每对局部 Z 角速度之差，分别对两侧施加等大反向力矩。控制方程为 `Q = −Bᵀ C B v`，解析速度切线 `R = Bᵀ C B`，该载荷的质量和位形切线为零。报告的铰角符号在同一翼上整体乘以 −side，不改变耗散或广义力。两翼间无交叉项。

扩展只向 Python 暴露添加载荷的接口。Python 和 C++ 两侧均校验有限、对称、半正定。单个端口可以短时受能，整翼总功率始终非正。等效矩阵无从单靠模态比辨认为四个实物铰的独立黏性参数。

补丁所涉及的 Project Chrono 源码按 [原许可](CHRONO-LICENSE) 再分发。仓库不包含上游完整代码、编译产物或 SWIG 生成文件。
