# 一阶温度前馈

LTC5100 的开环激光偏置温度控制，关闭二阶项。一阶系数按有符号 8 位、每位 2⁻¹³/K 量化。

在训练设备上对最低 BER 对应的电流和板温做一次线性最小二乘，以 25 °C 为标称温度。不同芯片需标定截距与斜率。此法依据器件手册。

原始资料：https://www.analog.com/media/en/technical-documentation/data-sheets/5100fs.pdf

运行入口与比较条件见上一级 README.md。
