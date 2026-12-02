
"""
GeneInsight AI
Stage 13 - Explainable AI Engine

Adapted from the Stage 12 Integrated Gradients experiments.

No training or model parameter updates.
Research and educational use only.
"""

import numpy as np
import torch

from application.inference import (
    validate_pair,
    encode_pair,
    HMM_FEATURE_NAMES,
    MODEL_NAME
)


IG_STEPS = 128
RETRY_STEPS = 512
CHUNK_SIZE = 16
CENTER = 100

CHANNEL_NAMES = [
    "REF_A", "REF_C", "REF_G", "REF_T",
    "ALT_A", "ALT_C", "ALT_G", "ALT_T",
    "DELTA_A", "DELTA_C", "DELTA_G", "DELTA_T",
    "MUTATION_MASK"
]


# =====================================================
# INTEGRATED GRADIENTS
# =====================================================

def integrated_gradients(
    fn,
    x,
    baseline,
    steps=IG_STEPS,
    chunk=CHUNK_SIZE
):

    if (
        x.shape != baseline.shape
        or x.shape[0] != 1
        or steps < 2
        or chunk < 1
    ):
        raise ValueError(
            "Invalid Integrated Gradients inputs."
        )

    x = x.detach()
    baseline = baseline.detach()

    delta = x - baseline

    total = torch.zeros_like(x)

    alphas = torch.linspace(
        0,
        1,
        steps + 1,
        dtype=x.dtype,
        device=x.device
    )

    # Trapezoidal integration.
    with torch.enable_grad():

        for start in range(
            0, len(alphas), chunk
        ):

            a = alphas[start:start + chunk]

            shape = (
                (len(a),)
                + (1,) * (x.ndim - 1)
            )

            inputs = (
                baseline
                + a.reshape(shape) * delta
            ).detach().requires_grad_(True)

            outputs = fn(inputs)

            gradients = torch.autograd.grad(
                outputs.sum(),
                inputs
            )[0]

            weights = torch.ones_like(a)

            if start == 0:
                weights[0] = 0.5

            if start + len(a) == len(alphas):
                weights[-1] = 0.5

            total += (
                gradients
                * weights.reshape(shape)
            ).sum(
                dim=0,
                keepdim=True
            )

    attribution = (
        delta * total / steps
    )

    with torch.no_grad():

        difference = float(
            (
                fn(x) - fn(baseline)
            ).item()
        )

    residual = difference - float(
        attribution.sum().item()
    )

    if (
        not torch.isfinite(attribution).all().item()
        or not np.isfinite(difference)
        or not np.isfinite(residual)
    ):
        raise RuntimeError(
            "Non-finite attribution detected."
        )

    return (
        attribution.detach(),
        difference,
        residual
    )


# =====================================================
# COMPLETENESS VERIFICATION
# =====================================================

def completeness_tolerance(difference):

    return max(
        0.02,
        0.05 * abs(difference)
    )


def verified_integrated_gradients(
    fn,
    x,
    baseline
):

    steps = IG_STEPS

    attribution, change, residual = (
        integrated_gradients(
            fn,
            x,
            baseline,
            steps=steps
        )
    )

    if abs(residual) > completeness_tolerance(
        change
    ):

        steps = RETRY_STEPS

        attribution, change, residual = (
            integrated_gradients(
                fn,
                x,
                baseline,
                steps=steps
            )
        )

    tolerance = completeness_tolerance(
        change
    )

    return {
        "attribution": attribution,
        "logit_change": change,
        "attribution_sum": float(
            attribution.sum().item()
        ),
        "residual": residual,
        "tolerance": tolerance,
        "steps": steps,
        "passed": bool(
            abs(residual) <= tolerance
        )
    }


# =====================================================
# CONTEXT BASELINE
# =====================================================

def build_context_baseline(x):

    if x.shape != (1, 13, 201):
        raise ValueError(
            "Expected mutation-aware CNN input "
            "with shape (1, 13, 201)."
        )

    baseline = x.clone()

    # Uniform nucleotide probability
    # for the REF and ALT channels.

    baseline[:, :8, :] = 0.25

    # Preserve the actual central mutation.

    baseline[:, :, CENTER] = (
        x[:, :, CENTER]
    )

    return baseline


# =====================================================
# EXPLAIN A SINGLE VARIANT
# =====================================================

def explain_variant(
    engine,
    reference_sequence,
    alternate_sequence,
    expected_prediction=None
):

    if MODEL_NAME != "joint_hybrid":
        raise RuntimeError(
            "This explanation implementation "
            "requires joint_hybrid."
        )

    model = engine.model

    if model.training:
        raise RuntimeError(
            "Model must be in evaluation mode."
        )

    if any(
        parameter.requires_grad
        for parameter in model.parameters()
    ):
        raise RuntimeError(
            "Expected frozen model parameters."
        )

    device = engine.device

    reference, alternate = validate_pair(
        reference_sequence,
        alternate_sequence
    )

    if expected_prediction is not None:

        if (
            expected_prediction["model"]
            != MODEL_NAME
            or expected_prediction["model_sha256"]
            != engine.model_hash
            or expected_prediction["protocol_sha256"]
            != engine.protocol_hash
        ):
            raise RuntimeError(
                "Prediction and explanation "
                "model provenance differ."
            )

    # Prepare encoded DNA inputs.

    r = torch.from_numpy(
        reference[None, :].copy()
    )

    a = torch.from_numpy(
        alternate[None, :].copy()
    )

    x = encode_pair(
        r,
        a,
        "mutation"
    ).to(device)

    # Mutation-specific baseline:
    # reference DNA compared with itself.

    mutation_baseline = encode_pair(
        r,
        r,
        "mutation"
    ).to(device)

    if x.shape != (1, 13, 201):
        raise RuntimeError(
            f"Unexpected CNN input shape: {x.shape}"
        )

    # Extract the actual HMM features.

    hmm_features, _ = (
        engine.extract_hmm_features(
            reference,
            alternate
        )
    )

    h = torch.from_numpy(
        hmm_features[None, :].copy()
    ).to(device)

    # HMM baseline:
    # frozen training-pool means.

    h0 = model.hmm_mean.detach().reshape(
        1, 4
    ).to(
        device=device,
        dtype=h.dtype
    )

    if (
        h.shape != (1, 4)
        or not torch.isfinite(h).all().item()
        or not torch.isfinite(h0).all().item()
    ):
        raise RuntimeError(
            "Invalid HMM feature values."
        )

    # Calculate the original prediction
    # and fixed CNN embedding.

    with torch.no_grad():

        original_logit = float(
            model(x, h).item()
        )

        raw_score = float(
            torch.sigmoid(
                model(x, h)
            ).item()
        )

        embedding = model.embedding(
            x
        ).detach()

    if expected_prediction is not None:

        difference = abs(
            raw_score
            - expected_prediction["raw_score"]
        )

        if difference > 2e-4:
            raise RuntimeError(
                "Explanation prediction differs "
                "from the original prediction."
            )

        operating_point = expected_prediction[
            "operating_point"
        ]

    else:

        operating_point = "max_f1"

    prediction = engine.predict(
        reference_sequence,
        alternate_sequence,
        operating_point=operating_point
    )

    # =================================================
    # EXPERIMENT 1: MUTATION-SPECIFIC ATTRIBUTION
    # =================================================

    def dna_function(inputs):

        expanded_hmm = h.expand(
            inputs.shape[0], -1
        )

        return model(
            inputs,
            expanded_hmm
        )

    mutation_result = (
        verified_integrated_gradients(
            dna_function,
            x,
            mutation_baseline
        )
    )

    # =================================================
    # EXPERIMENT 2: CONTEXT ATTRIBUTION
    # =================================================

    context_baseline = (
        build_context_baseline(x)
    )

    context_result = (
        verified_integrated_gradients(
            dna_function,
            x,
            context_baseline
        )
    )

    # =================================================
    # EXPERIMENT 3: HMM ATTRIBUTION
    # =================================================

    def hmm_function(inputs):

        expanded_embedding = embedding.expand(
            inputs.shape[0], -1
        )

        return model.forward_embedding(
            expanded_embedding,
            inputs
        )

    hmm_result = (
        verified_integrated_gradients(
            hmm_function,
            h,
            h0
        )
    )

    # =================================================
    # CONVERT ATTRIBUTIONS FOR THE USER INTERFACE
    # =================================================

    mutation_array = (
        mutation_result["attribution"]
        .cpu().numpy()[0]
    )

    context_array = (
        context_result["attribution"]
        .cpu().numpy()[0]
    )

    hmm_array = (
        hmm_result["attribution"]
        .cpu().numpy()[0]
    )

    bases = "ACGT"

    position_rows = []

    for index in range(201):

        position_rows.append({
            "relative_position": index - CENTER,
            "reference_base": bases[reference[index]],
            "alternate_base": bases[alternate[index]],
            "mutation_signed_ig": float(
                mutation_array[:, index].sum()
            ),
            "mutation_absolute_ig": float(
                np.abs(
                    mutation_array[:, index]
                ).sum()
            ),
            "context_signed_ig": float(
                context_array[:, index].sum()
            ),
            "context_absolute_ig": float(
                np.abs(
                    context_array[:, index]
                ).sum()
            )
        })

    hmm_rows = []

    baseline_values = (
        h0.cpu().numpy()[0]
    )

    for index, name in enumerate(
        HMM_FEATURE_NAMES
    ):

        hmm_rows.append({
            "feature": name,
            "feature_value": float(
                hmm_features[index]
            ),
            "baseline_value": float(
                baseline_values[index]
            ),
            "logit_attribution": float(
                hmm_array[index]
            )
        })

    # Channel-level attribution at the SNV.

    channel_rows = []

    for index, name in enumerate(
        CHANNEL_NAMES
    ):

        channel_rows.append({
            "channel": name,
            "mutation_attribution": float(
                mutation_array[index, CENTER]
            )
        })

    diagnostics = {}

    for name, result in [
        ("mutation", mutation_result),
        ("context", context_result),
        ("hmm", hmm_result)
    ]:

        diagnostics[name] = {
            key: value
            for key, value in result.items()
            if key != "attribution"
        }

    return {
        "model": MODEL_NAME,
        "prediction": prediction,
        "original_logit": original_logit,
        "position_attributions": position_rows,
        "hmm_attributions": hmm_rows,
        "mutation_channels": channel_rows,
        "diagnostics": diagnostics,
        "completeness_ok": all(
            result["passed"]
            for result in diagnostics.values()
        ),
        "research_only": True
    }

