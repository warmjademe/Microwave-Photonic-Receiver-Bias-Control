# baseline_13_PhotonicBayesOpt

属于无导频业务波形反馈搜索组。文献方法的接口适配。

Zhengqi Gao, Zhengxing Zhang, Duane S. Boning, “Automatic Synthesis of Broadband Silicon Photonic Devices via Bayesian Optimization,” Journal of Lightwave Technology, 40(24), 7879–7892 (2022). [期刊论文](https://doi.org/10.1109/JLT.2022.3207052) · [作者发布的 SimpleBO 函数](https://github.com/zhengqigao/BayesOpt-JLT2022/blob/0499ccda70b4faf3af137c8324396def7c5d9246/SimpleBO/simplebo.py)

原文搜索宽带硅光器件的几何参数。这里直接调用作者的 `bayes_opt`，用 [25,40] mA 的一个连续提议变量代替原设计变量。在测量回调中用 NumPy 就近取整、限制在合法的整数 mA 档，取整恰好遇到半数时取偶数。优化器保留自己的连续坐标。每次对实际电流测量调节前热状态下的一帧合路射频功率，以其负值（W）作为目标；每次重复请求都会消耗一个新的业务/噪声帧和一次预算。最终执行全部一百次观测中实测功率最大者的电流。代码沿用既有基线的 RF 表，将其 -10 log10(W) 读数换回 W。

每个状态重设作者的 NumPy 优化种子 0。初始 40 次、总计 100 次、采集函数 `['LCB1', 0.3]`；作者原文件中的高斯过程、核、重启次数和 COBYLA 内层优化全部保留。独立的仿真业务和噪声随机流不受优化种子影响。一次选档共用于该状态的 120 s、600 s 业务保持窗口。选档程序冻结并校验决定后，使用未来业务流对两个时长分别计数 BER。追加反馈成本同选档效果一并报告。

作者版本为 0499ccda70b4faf3af137c8324396def7c5d9246，源文件 SHA-256 为 `6fa693fe3a765501ce2ca38b69dc665265806988da9841765b106410fa730c99`。上游代码和 MIT 许可保存在 upstream/。每个状态的 100 行轨迹依次为连续提议值、执行电流、当次合路功率（W）。求解产生的数值收敛提示按状态计数归档。
