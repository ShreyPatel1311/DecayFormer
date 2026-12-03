"""hx with BatteryMFormer's *measured* side inputs, and no LLM.

Adds the SOC curve as a channel and per-cycle coulombic/energy efficiency,
all measured from the cell. Unlike HXF it does not use the Qwen3 embedding of
the test-protocol text, so the model needs no metadata or language model.
"""

from models.HX import Model as _HX


class Model(_HX):
    full_inputs = True
    use_condition = False
