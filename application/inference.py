
"""
GeneInsight AI
Stage 13 - Frozen CNN + HMM inference engine.

Research use only.
No model retraining or test-based optimization.
"""

import sys
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import stage9_cnn as s9
from cnn_model import encode_pair
from hybrid_model import HybridCNN
from hmm_core import load_hmm, paired_loglik


MODEL_NAME = "joint_hybrid"
WINDOW_SIZE = 201
CENTER = 100

NUCLEOTIDES = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}

HMM_FEATURE_NAMES = [
    "benign_ref_logp_per_base",
    "benign_delta_logp",
    "pathogenic_ref_logp_per_base",
    "pathogenic_delta_logp",
]

USED_COLUMNS = [0, 2, 3, 5]


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_file(path, expected_hash):
    path = Path(path)

    require(
        path.is_file(),
        f"Required file missing: {path}"
    )

    require(
        sha256(path) == expected_hash,
        f"Checksum mismatch: {path}"
    )

    return path


def encode_sequence(sequence):
    sequence = sequence.strip().upper()

    if len(sequence) != WINDOW_SIZE:
        raise ValueError(
            "DNA sequence must contain exactly 201 bases."
        )

    if any(base not in NUCLEOTIDES for base in sequence):
        raise ValueError(
            "Only A, C, G and T are supported."
        )

    return np.array(
        [NUCLEOTIDES[base] for base in sequence],
        dtype=np.uint8
    )


def validate_pair(reference, alternate):
    reference = encode_sequence(reference)
    alternate = encode_sequence(alternate)

    differences = np.flatnonzero(
        reference != alternate
    )

    if len(differences) != 1:
        raise ValueError(
            "Exactly one nucleotide substitution is required."
        )

    if differences[0] != CENTER:
        raise ValueError(
            "The mutation must be at the central position."
        )

    return reference, alternate


class GeneInsightEngine:

    def __init__(self, root=ROOT, device="cpu"):

        self.root = Path(root)
        self.device = torch.device(device)

        self.artifacts = self.root / "artifacts"
        self.reports = self.root / "reports"

        self.load_protocol()
        self.load_models()

    def load_protocol(self):

        protocol_path = (
            self.reports
            / "stage11"
            / "frozen_protocol.json"
        )

        report_path = (
            self.reports
            / "stage11"
            / "final_evaluation_report.txt"
        )

        self.protocol = read_json(protocol_path)

        self.protocol_hash = sha256(protocol_path)

        report_lines = report_path.read_text().splitlines()

        require(
            "FINAL STATUS: PASS" in report_lines,
            "Stage 11 evaluation is not verified."
        )

        require(
            f"Protocol SHA256: {self.protocol_hash}"
            in report_lines,
            "Frozen protocol does not match the final report."
        )

        self.identity = self.protocol["identity"]

        self.calibrator = self.protocol[
            "calibrators"
        ][MODEL_NAME]

        self.thresholds = self.protocol[
            "thresholds"
        ][MODEL_NAME]

        require(
            np.isfinite([
                self.calibrator["slope"],
                self.calibrator["intercept"]
            ]).all()
            and self.calibrator["slope"] >= 0,
            "Invalid frozen calibration parameters."
        )

        require(
            all(
                np.isfinite(self.thresholds[key])
                and 0 <= self.thresholds[key] <= 1
                for key in ("max_f1", "recall_target")
            ),
            "Invalid frozen thresholds."
        )

        print("Frozen Stage 11 protocol: PASS")

    def load_models(self):

        # Verify the original source code.
        for name, expected in self.identity[
            "source_hashes"
        ].items():

            verify_file(
                self.root / "src" / name,
                expected
            )

        # Verify the trained HMM manifest.
        fit_path = verify_file(
            self.artifacts / "hmm" / "fit_manifest.json",
            self.identity["fit_manifest_sha256"]
        )

        fit_manifest = read_json(fit_path)

        self.hmms = {}

        for name in ("benign", "pathogenic"):

            filename = f"{name}_hmm.npz"

            path = verify_file(
                self.artifacts / "hmm" / filename,
                fit_manifest["files"][filename]
            )

            self.hmms[name] = load_hmm(path)

        # Verify the original mutation-aware CNN.
        cnn_path = verify_file(
            self.artifacts
            / "cnn"
            / "mutation"
            / "best.pt",
            self.identity["model_hashes"]["mutation"]
        )

        cnn_checkpoint = s9.read_checkpoint(cnn_path)

        # Verify the trained hybrid model.
        hybrid_path = verify_file(
            self.artifacts
            / "hybrid"
            / MODEL_NAME
            / "best.pt",
            self.identity["model_hashes"][MODEL_NAME]
        )

        checkpoint = s9.read_checkpoint(hybrid_path)

        require(
            checkpoint["mode"] == MODEL_NAME,
            "Incorrect hybrid model checkpoint."
        )

        normalization = checkpoint[
            "config"
        ]["normalization"]

        require(
            normalization["feature_names"]
            == HMM_FEATURE_NAMES,
            "Incorrect HMM feature order."
        )

        mean = np.asarray(
            normalization["mean"],
            dtype=np.float32
        )

        scale = np.asarray(
            normalization["scale"],
            dtype=np.float32
        )

        require(
            mean.shape == (4,)
            and scale.shape == (4,)
            and np.isfinite(mean).all()
            and np.isfinite(scale).all()
            and np.all(scale > 0),
            "Invalid normalization parameters."
        )

        self.model = HybridCNN(
            MODEL_NAME,
            cnn_checkpoint["state_dict"],
            mean,
            scale
        )

        self.model.load_state_dict(
            checkpoint["state_dict"],
            strict=True
        )

        self.model = self.model.to(self.device)
        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.model_hash = sha256(hybrid_path)

        print("Benign HMM: PASS")
        print("Pathogenic HMM: PASS")
        print("Mutation-aware CNN: PASS")
        print("Fine-tuned hybrid CNN + HMM: PASS")

    def extract_hmm_features(
        self, reference, alternate
    ):

        reference = reference.reshape(1, WINDOW_SIZE)
        alternate = alternate.reshape(1, WINDOW_SIZE)

        features = []

        details = {}

        for name in ("benign", "pathogenic"):

            ref_ll, alt_ll, delta = paired_loglik(
                self.hmms[name],
                reference,
                alternate,
                CENTER
            )

            ref_ll = float(np.asarray(ref_ll).item())
            alt_ll = float(np.asarray(alt_ll).item())
            delta = float(np.asarray(delta).item())

            details[name] = {
                "reference_log_likelihood": ref_ll,
                "alternate_log_likelihood": alt_ll,
                "mutation_difference": delta
            }

            features.extend([
                ref_ll / WINDOW_SIZE,
                alt_ll / WINDOW_SIZE,
                delta
            ])

        features = np.asarray(
            features,
            dtype=np.float32
        )[USED_COLUMNS]

        require(
            np.isfinite(features).all(),
            "Non-finite HMM features."
        )

        return features, details

    def calibrate(self, score):

        score = np.clip(
            score,
            1e-7,
            1 - 1e-7
        )

        probability = expit(
            self.calibrator["slope"] * logit(score)
            + self.calibrator["intercept"]
        )

        return float(probability)

    def predict(
        self,
        reference_sequence,
        alternate_sequence,
        operating_point="max_f1"
    ):

        if operating_point not in self.thresholds:
            raise ValueError("Invalid operating point.")

        reference, alternate = validate_pair(
            reference_sequence,
            alternate_sequence
        )

        hmm_features, hmm_details = (
            self.extract_hmm_features(
                reference,
                alternate
            )
        )

        reference_tensor = torch.from_numpy(
            reference[None, :].copy()
        )

        alternate_tensor = torch.from_numpy(
            alternate[None, :].copy()
        )

        cnn_input = encode_pair(
            reference_tensor,
            alternate_tensor,
            "mutation"
        ).to(self.device)

        hmm_input = torch.from_numpy(
            hmm_features[None, :].copy()
        ).to(self.device)

        with torch.inference_mode():

            logits = self.model(
                cnn_input,
                hmm_input
            )

            raw_score = float(
                torch.sigmoid(logits).item()
            )

        require(
            np.isfinite(raw_score),
            "Invalid model prediction."
        )

        probability = self.calibrate(raw_score)

        threshold = float(
            self.thresholds[operating_point]
        )

        predicted_label = int(
            probability >= threshold
        )

        classification = (
            "Pathogenic"
            if predicted_label == 1
            else "Benign"
        )

        bases = "ACGT"

        return {
            "model": MODEL_NAME,
            "classification": classification,
            "predicted_label": predicted_label,
            "raw_score": raw_score,
            "calibrated_score": probability,
            "threshold": threshold,
            "operating_point": operating_point,
            "mutation": (
                f"{bases[reference[CENTER]]}>"
                f"{bases[alternate[CENTER]]}"
            ),
            "sequence_length": WINDOW_SIZE,
            "hmm_features": dict(
                zip(
                    HMM_FEATURE_NAMES,
                    hmm_features.astype(float).tolist()
                )
            ),
            "hmm_details": hmm_details,
            "model_sha256": self.model_hash,
            "protocol_sha256": self.protocol_hash,
            "research_only": True
        }


if __name__ == "__main__":

    engine = GeneInsightEngine()

    print("\nGENEINSIGHT AI")
    print("Inference engine initialized.")
    print("Device:", engine.device)
    print("Model:", MODEL_NAME)
    print("Operating points:", engine.thresholds)
    print("FINAL STATUS: PASS")

