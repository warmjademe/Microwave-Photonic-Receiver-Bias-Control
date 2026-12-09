# 直接调制激光器 LSTM 代理模型

Hernandez 等，Journal of Lightwave Technology。两层堆叠 LSTM，宽 128，线性读出，MSE，Adam 学习率 0.0001，β=(0.999,0.99)。

原模型预测激光器波形。这里用前一板温与当前接收统计两个时间步、一个待评估电流，输出该动作的预测 BER，再从 16 档取最小值。固定实现设定为 60 轮、batch 1024，不使用验证性能选择轮数。

原始资料：https://doi.org/10.1109/JLT.2025.3647350

运行入口与比较条件见上一级 README.md。
