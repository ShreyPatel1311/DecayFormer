"""HXM with the master-curve head replaced by a free-form trajectory head.

Head ablation for DecayFormer. Inputs, backbone, SOC branch and training recipe
are identical to HXM; only head_type changes from "rateshape" to "free":

  rateshape  SOH(t) = level * s(t / ell): a lifetime scalar ell and a monotone
             non-increasing shape s over fraction of life, anchored at the
             cell's observed starting SOH.
  free       SOH at fixed cycle knots, interpolated over absolute cycles: no
             lifetime scalar, no monotonicity, no starting-level anchor (the
             level has to be learned from the inputs, which include SOH history).

Comparing the two on the benchmark folds and on the cross-dataset cells tests
whether the master curve is what lets the model transfer.
"""

from models.HX import Model as _HX


class Model(_HX):
    full_inputs = True
    use_condition = False
    arch_override = {"head_type": "free"}
