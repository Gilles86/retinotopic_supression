"""DN gain-field model in which a field can weigh the activation and the normalization pool differently.

Parent: ``DNDynamicAttentionFieldPRF2D`` (the field multiplies the stimulus before both pools, as in Reynolds & Heeger,
2009). With F_c(g) the sustained field of HP condition c, D and T the transient distractor and target fields::

    A(t, g) = max(max(1 + (1 + κ) F_c, 0) + D + (1 + κ_T) T, 0)      field on the activation pool
    Q(t, g) = max(max(1 + (1 − κ) F_c, 0) + D + (1 − κ_T) T, 0)      field on the normalization pool
    N(t)    = (a ⟨S_β A, G_c⟩ + b) / (c |a| ⟨S_β Q, G_s⟩ + d) − b / d

κ = κ_T = 0 is the parent exactly; +1 puts the field (weight 2) on the activation pool only, −1 on the normalization
pool only. Shared per subject × ROI. ``free``: 'kappa' (sustained tilt, κ_T = 0) or 'kappa_T' (target tilt, κ = 0).
The two columns are appended to the parent's (identity transform).
"""
from __future__ import annotations

import tensorflow as tf

from retsupp.modeling.dn_attention_field import (NEURAL_BASELINE, SRF_SIZE, SURROUND_BASELINE,
                                                 DNDynamicAttentionFieldPRF2D)
from retsupp.modeling.dog_centre_surround_field import NEW as KAPPA_NAME
from retsupp.modeling.dog_centre_surround_field import NEW_T as KAPPA_T_NAME
from retsupp.modeling.dog_centre_surround_field import DoGCentreSurroundField

N_DN = len(DNDynamicAttentionFieldPRF2D.parameter_labels)   # 18
IX = {KAPPA_NAME: N_DN, KAPPA_T_NAME: N_DN + 1}


class DNPoolField(DNDynamicAttentionFieldPRF2D):
    parameter_labels = DNDynamicAttentionFieldPRF2D.parameter_labels + [KAPPA_NAME, KAPPA_T_NAME]
    field_sum = DoGCentreSurroundField.field_sum

    def __init__(self, *, free=KAPPA_NAME, **kwargs):
        if free not in IX:
            raise ValueError(free)
        super().__init__(**kwargs)
        self._free_tilt = free

    @tf.function
    def _basis_predictions(self, paradigm, parameters):
        p = parameters[:, :, :N_DN]
        beta = p[0, 0, 15]
        s = paradigm * (1.0 + (beta - 1.0) * self._tf_item_mask)[tf.newaxis, tf.newaxis, :]
        kappa, kappa_t = parameters[0, 0, IX[KAPPA_NAME]], parameters[0, 0, IX[KAPPA_T_NAME]]
        f = self.field_sum(p)                                                  # (C, G)
        ci = self._tf_condition_indicator                                      # (T, C)
        dist = self._tf_sign * self._attention_modulation_dynamic_v3(p)        # (T, G)
        targ = self._tf_sign * self._attention_modulation_target(p)            # (T, G)

        def field(k, kt):
            sustained = tf.einsum('tc,cg->tg', ci, tf.maximum(1.0 + k * f, 0.0))
            return tf.maximum(sustained + dist + kt * targ, 0.0)[tf.newaxis]

        sd = p[..., 2:3]
        rf = self._gauss(p, sd)
        srf = self._gauss(p, sd * p[..., SRF_SIZE:SRF_SIZE + 1])
        a, c = p[:, :, 4][:, tf.newaxis, :], p[:, :, 5][:, tf.newaxis, :]
        b, d = p[:, :, NEURAL_BASELINE][:, tf.newaxis, :], p[:, :, SURROUND_BASELINE][:, tf.newaxis, :]
        act = tf.einsum('btg,bvg->btv', s * field(1.0 + kappa, 1.0 + kappa_t), rf)
        norm = tf.einsum('btg,bvg->btv', s * field(1.0 - kappa, 1.0 - kappa_t), srf)
        return (a * act + b) / (c * tf.abs(a) * norm + d) - b / d

    def _tilts(self, parameters):
        cols = [parameters[:, i:i + 1] if n == self._free_tilt else tf.zeros_like(parameters[:, i:i + 1])
                for n, i in IX.items()]
        return tf.concat(cols, axis=1)

    @tf.function
    def _transform_parameters_forward(self, parameters):
        return tf.concat([super()._transform_parameters_forward(parameters[:, :N_DN]), self._tilts(parameters)], axis=1)

    @tf.function
    def _transform_parameters_backward(self, parameters):
        return tf.concat([super()._transform_parameters_backward(parameters[:, :N_DN]), self._tilts(parameters)], axis=1)
