"""hx with BatteryMFormer's side inputs (SOC curve, CE/EE, condition embedding).

Identical to models/HX.py except that it also consumes the three inputs
BatteryMFormer gets, so the two models see the same information.
"""

from models.HX import Model as _HX


class Model(_HX):
    full_inputs = True
    use_condition = True
