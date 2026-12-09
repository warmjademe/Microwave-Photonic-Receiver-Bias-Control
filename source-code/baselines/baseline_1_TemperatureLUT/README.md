# 按板温查偏置表

MAX24002 的偏置电流查表模式。8 位温度 ADC 的高 7 位寻址，表长 128，典型分辨率 0.85 °C/LSB。

25 °C 对应原始 ADC 码 128 为接口标定约定。在每个有训练样本的地址上，选择总误码数最少的电流，空地址沿用最近有效地址。仅用板温，不区分载频。原芯片的 DAC 输出映射到本机的 16 档。

原始资料：https://www.analog.com/media/en/technical-documentation/data-sheets/MAX24002.pdf

运行入口与比较条件见上一级 README.md。
