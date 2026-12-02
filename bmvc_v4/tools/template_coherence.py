"""TemplateCoherence — NOVEL tool for template-based ID-document forensics.

Idea
----
Datasets like FantasyID have a closed vocabulary of card templates (13 in
FantasyID's case). Real cards from the SAME template carry very tight
priors on:

  • where each field appears (bbox-centroid in normalised image space),
  • how big each field is (bbox area, aspect ratio),
  • what its text-stroke statistics look like (font size, stroke width,
    glyph height).

A forger working from a stolen template can only respect these priors
APPROXIMATELY. We learn per-(template, field_type) Gaussian priors from
the annotated field regions of the training split and at test time output a Mahalanobis
distance per candidate region. Large distance = the region is in an
unexpected place / size / shape for its claimed field_type on this
template → forgery candidate.

This is novel for ID-document forensics: no prior forensic-agent paper
or pixel-CNN forensic network learns per-template field-position
priors. It is specifically motivated by the closed-vocabulary template
structure of FantasyID-style benchmarks.

Storage: per-(template, field_type) parameters fit in a small JSON
(< 50 KB for all 13 FantasyID templates × ~10 fields). No GPU, no
neural network — pure NumPy.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------- helpers
_TEMPLATE_RE = re.compile(r"([a-z]+(?:[0-9])?)[-_]")


def template_from_path(path: str) -> str:
    """Extract template name from a FantasyID image basename.

    Examples
    --------
    >>> template_from_path("train/attack/digital_1/iphone15pro/usa-009_03.jpg")
    'usa'
    >>> template_from_path("test/bonafide/scan/chinese-NF-1042.jpg")
    'chinese'
    """
    base = os.path.basename(path)
    m = _TEMPLATE_RE.match(base.lower())
    return m.group(1) if m else "unknown"


def _xyxy_norm_to_features(bbox_norm: Sequence[float]) -> np.ndarray:
    """Convert (x0,y0,x1,y1) → (cx, cy, w, h, log_area, aspect)."""
    x0, y0, x1, y1 = bbox_norm
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    log_area = math.log(w * h)
    aspect = math.log(w / h)
    return np.array([cx, cy, w, h, log_area, aspect], dtype=np.float64)


# --------------------------------------------------------- the fitted prior
@dataclass
class FieldPrior:
    """Per-(template, field_type) Gaussian prior."""
    template: str
    field_type: str
    n: int  # number of samples used to fit
    mean: List[float]  # 6-dim
    cov: List[List[float]]  # 6x6
    inv_cov: Optional[List[List[float]]] = None
    logdet: Optional[float] = None

    def mahalanobis(self, feat: np.ndarray) -> float:
        mu = np.asarray(self.mean, dtype=np.float64)
        if self.inv_cov is None:
            # compute lazily
            cov = np.asarray(self.cov, dtype=np.float64)
            ic = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))
        else:
            ic = np.asarray(self.inv_cov, dtype=np.float64)
        d = feat - mu
        return float(np.sqrt(max(d @ ic @ d, 0.0)))


# --------------------------------------------------------- fit + serialise
class TemplateCoherence:
    """Fit + score per-(template, field_type) Gaussian priors."""

    def __init__(self):
        self.priors: Dict[Tuple[str, str], FieldPrior] = {}

    # ------------- fit ----------------------------------------------
    def fit(self, samples: List[dict], min_n: int = 5) -> "TemplateCoherence":
        """Fit priors from a list of training samples.

        Each sample is a dict with keys:
          - image_path (str)               → derives template
          - gt_field_names ([str])         → list of field labels
          - gt_boxes_norm ([[x0,y0,x1,y1]])→ corresponding bboxes
        """
        buckets: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
        for s in samples:
            tpl = template_from_path(
                s.get("image_path") or s.get("image_id", ""))
            names = s.get("gt_field_names") or []
            boxes = s.get("gt_boxes_norm") or []
            if len(names) != len(boxes):
                # If we don't have per-field names, skip — we can still learn
                # a "any altered region" prior under field_type='ANY'.
                for bb in boxes:
                    buckets[(tpl, "ANY")].append(_xyxy_norm_to_features(bb))
                continue
            for name, bb in zip(names, boxes):
                ft = (name or "any").lower()
                buckets[(tpl, ft)].append(_xyxy_norm_to_features(bb))
                buckets[(tpl, "ANY")].append(_xyxy_norm_to_features(bb))

        for (tpl, ft), feats in buckets.items():
            if len(feats) < min_n:
                continue
            X = np.stack(feats, axis=0)
            mu = X.mean(axis=0)
            cov = np.cov(X.T) if X.shape[0] > 1 else np.eye(X.shape[1])
            cov_reg = cov + 1e-4 * np.eye(cov.shape[0])
            ic = np.linalg.pinv(cov_reg)
            sign, logdet = np.linalg.slogdet(cov_reg)
            self.priors[(tpl, ft)] = FieldPrior(
                template=tpl,
                field_type=ft,
                n=len(feats),
                mean=mu.tolist(),
                cov=cov.tolist(),
                inv_cov=ic.tolist(),
                logdet=float(logdet),
            )
        return self

    # ------------- score --------------------------------------------
    def score(self,
              image_path: str,
              bbox_norm: Sequence[float],
              field_type: Optional[str] = None) -> Dict[str, float]:
        """Score one candidate region.

        Returns:
          {"template": str, "field_type": str, "mahalanobis": float,
           "prior_n": int, "fallback": bool}

        If no specific (template, field_type) prior exists, falls back to
        (template, ANY); then to (unknown, field_type); then to a constant.
        """
        tpl = template_from_path(image_path)
        feat = _xyxy_norm_to_features(bbox_norm)
        ft = (field_type or "ANY").lower()
        fallback = False
        prior = self.priors.get((tpl, ft))
        if prior is None:
            prior = self.priors.get((tpl, "ANY"))
            fallback = True
        if prior is None:
            # global ANY
            for key, p in self.priors.items():
                if key[1] == "ANY":
                    prior = p
                    fallback = True
                    break
        if prior is None:
            return {
                "template": tpl,
                "field_type": ft,
                "mahalanobis": 5.0,
                "prior_n": 0,
                "fallback": True
            }
        return {
            "template": tpl,
            "field_type": ft,
            "mahalanobis": prior.mahalanobis(feat),
            "prior_n": prior.n,
            "fallback": fallback
        }

    # ------------- persistence --------------------------------------
    def save(self, path: str) -> None:
        payload = {
            "templates": sorted(set(t for (t, _) in self.priors)),
            "field_types": sorted(set(f for (_, f) in self.priors)),
            "priors": [asdict(p) for p in self.priors.values()],
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "TemplateCoherence":
        tc = cls()
        payload = json.load(open(path))
        for p in payload["priors"]:
            fp = FieldPrior(**p)
            tc.priors[(fp.template, fp.field_type)] = fp
        return tc


# ----------------------------------------------------------- CLI fit + smoke
def _load_fid_train_samples(jsonl_path: str) -> List[dict]:
    """Walk canonical_train.jsonl (or similar) and return only FID samples
    with per-field GT names. Falls back to gt_boxes_norm with ANY label."""
    samples = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("domain") != "fid":
                continue
            samples.append(r)
    return samples


def fit_from_canonical_train(train_jsonl: str, out_json: str) -> dict:
    """Convenience: fit a TemplateCoherence from canonical_train.jsonl."""
    samples = _load_fid_train_samples(train_jsonl)
    tc = TemplateCoherence()
    tc.fit(samples)
    tc.save(out_json)
    return {
        "n_samples": len(samples),
        "n_priors": len(tc.priors),
        "templates": sorted(set(t for (t, _) in tc.priors)),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train",
        default=os.path.join(os.environ.get("TAMPERLENS_DATA", "data"),
                             "splits", "canonical_train.jsonl"),
        help="canonical training JSONL (output of build_canonical_split.py)")
    ap.add_argument(
        "--out",
        default=os.path.join("artifacts", "template_coherence_prior.json"),
    )
    ap.add_argument("--smoke",
                    action="store_true",
                    help="run a smoke test scoring a few candidate regions")
    args = ap.parse_args()

    stats = fit_from_canonical_train(args.train, args.out)
    print(json.dumps(stats, indent=2))

    if args.smoke:
        tc = TemplateCoherence.load(args.out)
        # Score one known-FID image's true face slot vs. a wildly-off bbox
        test_image = "test/attack/digital_3/huawei/usa-009_03.jpg"
        true_face_bbox = [0.040, 0.450, 0.300, 0.870]  # left portrait
        weird_bbox = [0.50, 0.05, 0.95, 0.20]  # top-right corner
        in_dist = tc.score(test_image, true_face_bbox, field_type="face")
        out_dist = tc.score(test_image, weird_bbox, field_type="face")
        print("--- smoke: in-distribution face bbox ---")
        print(json.dumps(in_dist, indent=2))
        print("--- smoke: out-of-distribution face bbox ---")
        print(json.dumps(out_dist, indent=2))
        assert out_dist["mahalanobis"] > in_dist["mahalanobis"], \
            "smoke fail: out-of-distribution should score higher"
        print("OK smoke passed")
