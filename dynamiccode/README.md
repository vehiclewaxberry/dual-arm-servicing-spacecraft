# S29-R 漂浮基座与双机械臂耦合动力学

本目录给出独立的数值算例。Python 用 NumPy 数组和函数求解，MATLAB 用几何示意图显示运动。无需 CAD，也不附带原始参数或计算结果。

## 刚体算例

在仓库根目录运行以下命令。需要 Python 3.10 或更高版本和 NumPy。仅可选的 `plot_response.py` 需要 Matplotlib。

```sh
cd dynamiccode
python extract.py
python verify.py
python demo.py
```

`extract.py` 按 `../01_project/model_inputs/research_inputs.json` 核验本地 13 个参数文件的长度和 SHA-256，生成数值表。若校验失败，请先核对输入文件版本和换行符。算例从 SVC00 静止出发，基座无外力和外力矩，A1 关节施加 0.05 N·m 持续 1 s，其余活动关节被动响应。锁定夹指时为 18 自由度，释放夹指时为 22 自由度。

在 MATLAB 中将当前文件夹切换到 `dynamiccode`，运行 `s29_view`。可用 `s29_view('check',18)` 和 `s29_view('check',22)` 检查动量、功和能量的数值残差。

## 可选的柔性太阳翼参考算例

完成上述参数提取后，在同一目录运行以下命令。

```sh
python prepare_wing.py
python verify_wings.py
python wing_demo.py
```

`prepare_wing.py` 只通过本地 `git show` 读取历史提交 `622f40c8211932858af09aeeb92f597a89a03b35` 中的 `SOLAR_ARRAY_R2_GEOMETRY_CANDIDATE_V1.yaml` 和 `R2_HF_MODEL_V3.yaml`。若浅克隆缺少该提交，可先运行 `git fetch https://github.com/vehiclewaxberry/dual-arm-servicing-spacecraft.git tag s29-r-native-r1`。仅有源码压缩包时仍可运行刚体算例。

每侧三片翼板，按展开锁止状态下的小变形建模。名义算例保留每侧 3 阶弯曲和 4 阶扭转模态，与 18 个刚体自由度耦合，共 32 自由度。安装位置取基座两侧面中心对称布置，按未变形构型扣除翼的质量和惯量贡献以避免重复计入。历史 R2 工程估计和安装假设仅供敏感性分析，尚未用 S29-R 实测数据标定。

在 MATLAB 运行 `s29_wings` 回放 Python 输出。可用 `python verify_wings.py --full` 进一步检查数值收敛。守恒和收敛检查只能检验数值实现，无法验证实物参数。运行生成的 `data/` 和 `results/` 仅供本地使用。
