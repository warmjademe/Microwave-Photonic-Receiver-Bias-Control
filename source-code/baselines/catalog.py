"""Frozen method identifiers, protocol groups and extra reference strategies."""
MULTIVARIABLE_LUT = 'baseline_11_MultivariableLUT'
FIXED_40_MA = 'baseline_12_FixedBias40mA'
PHOTONIC_BO = 'baseline_13_PhotonicBayesOpt'
GROUPS={
 '板温标定与物理前馈': ('baseline_1_TemperatureLUT','baseline_2_LinearFeedforward','baseline_3_QuadraticFeedforward','baseline_4_DFBWavelengthFeedforward'),
 '离线学习后单次选档': ('baseline_5_DMLSurrogate','baseline_6_ThermalConditionedNetwork','baseline_7_OpticalGPR'),
 '光功率反馈控制': ('baseline_8_OpticalPowerAPC',),
 '业务波形反馈寻优': ('baseline_9_SweepNelderMead','baseline_10_DONE',PHOTONIC_BO),
 '工程对照': (MULTIVARIABLE_LUT, FIXED_40_MA),
}
FEEDBACK_METHODS = GROUPS['光功率反馈控制'] + GROUPS['业务波形反馈寻优']
NUMBERED=tuple(sorted((n for group in GROUPS.values() for n in group),key=lambda n:int(n.split('_')[1])))
REFERENCE=('fixed-25ma','fixed-36ma')
METHODS=NUMBERED+REFERENCE
