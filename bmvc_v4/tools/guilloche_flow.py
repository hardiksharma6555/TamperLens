"""GuillochéFlowConsistency — NOVEL tool for printed-ID-document forensics.

Idea
----
Every real ID card carries a printed security pattern (guilloché / rosette /
fine repeating waves) that flows *behind* text and face regions during the
PVC printing process. When a region is digitally paste-modified (face swap,
text inpaint), the pattern is destroyed or replaced in that region while
continuing in the surrounding card area.

This tool quantifies that flow:

  1. estimate the card's dominant guilloché spatial-frequency band from
     non-text card areas (mask out OCR + face boxes);
  2. for each candidate region, measure the in-region energy of that
     same frequency band;
  3. compare in-region energy to the surround → continuity score in [0,1].

A high score = the printed pattern flows continuously under the region
(genuine print). A low score = the pattern is broken or replaced
(candidate manipulation).

This is novel for ID-document forensics: no prior forensic-agent paper
(UniShield, AgentFoX, T2Agent, ForenAgent) and no prior pixel-CNN forensic
network (TruFor, DAF, DTD, MVSS-Net, CAT-Net) uses guilloché-flow analysis.
It is also stdlib + numpy + opencv only — no GPU, no learning.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


# -------------------------------------------------------------- helpers
def _to_gray(image_bgr: np.ndarray) -> np.ndarray:
    if image_bgr.ndim == 3:
        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return image_bgr


def _normalised_bbox_to_pixel(bbox_norm: Sequence[float], h: int,
                              w: int) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox_norm
    px0 = max(0, int(round(x0 * w)))
    py0 = max(0, int(round(y0 * h)))
    px1 = min(w, int(round(x1 * w)))
    py1 = min(h, int(round(y1 * h)))
    return px0, py0, px1, py1


def _band_energy(power_2d: np.ndarray, r_lo: float, r_hi: float) -> float:
    """Sum of power in a radial frequency band [r_lo, r_hi] of a 2-D
    power spectrum (already shifted so DC is at the centre)."""
    h, w = power_2d.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((h, w))
    r = np.sqrt((xx - cx)**2 + (yy - cy)**2) / max(min(h, w) / 2.0, 1.0)
    mask = (r >= r_lo) & (r < r_hi)
    return float(power_2d[mask].sum())


# --------------------------------------------------------- main entry
@dataclass
class GuillocheReport:
    bbox_norm: Tuple[float, float, float, float]
    inside_band_energy: float
    outside_band_energy: float
    band: Tuple[float, float]
    flow_score: float  # in [0,1]; high = pattern flows under region


class GuillocheFlowConsistency:
    """Estimate guilloché continuity under candidate regions.

    Usage:
        gfc = GuillocheFlowConsistency()
        bg_band = gfc.estimate_card_band(image, exclude_bboxes=[...])
        for region in candidate_regions:
            report = gfc.score_region(image, region.bbox_norm, bg_band)
            print(report.flow_score)
    """

    def __init__(self,
                 n_radial_bins: int = 32,
                 default_band: Tuple[float, float] = (0.10, 0.35)):
        self.n_radial_bins = n_radial_bins
        self.default_band = default_band

    # ---------- 1) estimate the card's dominant pattern band ---------
    def estimate_card_band(
        self,
        image_bgr: np.ndarray,
        exclude_bboxes_norm: Sequence[Sequence[float]] = ()
    ) -> Tuple[float, float]:
        """Find the radial band where guilloché energy peaks across the
        non-text, non-face card area.

        Returns (r_lo, r_hi) in normalised radial units ∈ [0, 1].
        """
        gray = _to_gray(image_bgr).astype(np.float32)
        h, w = gray.shape
        mask = np.ones((h, w), dtype=np.float32)
        for bb in exclude_bboxes_norm:
            x0, y0, x1, y1 = _normalised_bbox_to_pixel(bb, h, w)
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = 0
        # Replace excluded regions with mean of remaining card
        m = mask.astype(bool)
        if m.sum() == 0:
            return self.default_band
        fill = gray[m].mean()
        bg = np.where(m, gray, fill)
        # FFT power spectrum
        F = np.fft.fft2(bg)
        P = np.abs(np.fft.fftshift(F))**2
        # Radial-bin profile
        cy, cx = h // 2, w // 2
        yy, xx = np.indices((h, w))
        r = np.sqrt((xx - cx)**2 + (yy - cy)**2) / max(min(h, w) / 2.0, 1.0)
        rmax = float(r.max())
        bins = np.linspace(0.0, rmax, self.n_radial_bins + 1)
        prof = np.zeros(self.n_radial_bins, dtype=np.float64)
        for i in range(self.n_radial_bins):
            sel = (r >= bins[i]) & (r < bins[i + 1])
            if sel.any():
                prof[i] = P[sel].sum()
        # Discard DC + first 2 bins (low-freq global tone) and last 2 bins
        # (very high-freq noise), then find the peak.
        candidate_bins = list(range(2, self.n_radial_bins - 2))
        if not candidate_bins:
            return self.default_band
        peak_bin = candidate_bins[int(np.argmax(prof[candidate_bins]))]
        # Define the band as ±1 bin around peak
        r_lo = bins[max(peak_bin - 1, 0)]
        r_hi = bins[min(peak_bin + 2, self.n_radial_bins)]
        return float(r_lo / rmax), float(r_hi / rmax)

    # ---------- 2) score a single region ----------------------------
    def score_region(self, image_bgr: np.ndarray, bbox_norm: Sequence[float],
                     band: Tuple[float, float]) -> GuillocheReport:
        """Return guilloché-flow score for a single candidate region.

        flow_score = inside-band-energy / (inside-band-energy + ε)
                     normalised against the same band's surround
        High = pattern flows under the region (genuine).
        Low  = pattern broken / replaced (suspect).
        """
        gray = _to_gray(image_bgr).astype(np.float32)
        h, w = gray.shape
        x0, y0, x1, y1 = _normalised_bbox_to_pixel(bbox_norm, h, w)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return GuillocheReport(tuple(bbox_norm), 0.0, 0.0, band, 0.5)
        inside = gray[y0:y1, x0:x1]
        # Surround = same-size dilation around the region
        pad_x = max(8, (x1 - x0) // 2)
        pad_y = max(8, (y1 - y0) // 2)
        sx0, sy0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
        sx1, sy1 = min(w, x1 + pad_x), min(h, y1 + pad_y)
        ring = gray[sy0:sy1, sx0:sx1].copy()
        # Zero-out the inside from the ring to get pure surround energy
        rel_x0, rel_y0 = x0 - sx0, y0 - sy0
        rel_x1, rel_y1 = x1 - sx0, y1 - sy0
        if (rel_x1 > rel_x0) and (rel_y1 > rel_y0):
            ring[rel_y0:rel_y1, rel_x0:rel_x1] = ring.mean()
        # FFT power for both
        def _band_e(patch):
            F = np.fft.fft2(patch - patch.mean())
            P = np.abs(np.fft.fftshift(F))**2
            ph, pw = P.shape
            cy_, cx_ = ph // 2, pw // 2
            yy, xx = np.indices((ph, pw))
            r = np.sqrt((xx - cx_)**2 +
                        (yy - cy_)**2) / max(min(ph, pw) / 2.0, 1.0)
            sel = (r >= band[0]) & (r < band[1])
            return float(P[sel].sum() / max(sel.sum(), 1))

        e_in = _band_e(inside)
        e_ring = _band_e(ring)
        # Score: how close is in-region band energy to surround?
        # = min(e_in, e_ring) / max(e_in, e_ring); 1 = matched, 0 = broken
        if max(e_in, e_ring) < 1e-9:
            score = 0.5
        else:
            score = float(min(e_in, e_ring) / max(e_in, e_ring))
        return GuillocheReport(tuple(map(float, bbox_norm)), e_in, e_ring,
                               band, score)

    # ---------- 3) batch wrapper ------------------------------------
    def rank(
        self,
        image_bgr: np.ndarray,
        regions: Sequence[Sequence[float]],
        exclude_for_estimate: Optional[Sequence[Sequence[float]]] = None
    ) -> List[GuillocheReport]:
        """Convenience: estimate the band from regions (mask them all out)
        and score each region. Returns reports sorted by flow_score ascending
        (most suspect first)."""
        if exclude_for_estimate is None:
            exclude_for_estimate = regions
        band = self.estimate_card_band(image_bgr, exclude_for_estimate)
        reports = [self.score_region(image_bgr, bb, band) for bb in regions]
        reports.sort(key=lambda r: r.flow_score)
        return reports


# ----------------------------------------------------------- CLI smoke test
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image",
                    default=None,
                    help="path to one ID-card image to smoke-test")
    args = ap.parse_args()

    if args.image is None:
        # Self-test with a synthetic image: stripe pattern (guilloché stand-in)
        # + a "patched" region with random noise.
        h, w = 400, 600
        xs = np.arange(w)
        wave = np.tile(127 + 100 * np.sin(2 * np.pi * xs / 20.0),
                       (h, 1)).astype(np.uint8)
        img = np.stack([wave, wave, wave], axis=-1)
        # Replace a region with random noise (simulate paste-over)
        np.random.seed(0)
        img[120:240, 200:380] = np.random.randint(0,
                                                  255, (120, 180, 3),
                                                  dtype=np.uint8)
        gfc = GuillocheFlowConsistency()
        bb_noise = [200 / w, 120 / h, 380 / w, 240 / h]  # tampered
        bb_clean = [50 / w, 50 / h, 180 / w, 100 / h]  # clean
        band = gfc.estimate_card_band(img, exclude_bboxes_norm=[bb_noise])
        r_noise = gfc.score_region(img, bb_noise, band)
        r_clean = gfc.score_region(img, bb_clean, band)
        print(f"estimated band: {band}")
        print(f"tampered region flow_score: {r_noise.flow_score:.3f}  "
              f"(should be LOW)")
        print(f"clean region    flow_score: {r_clean.flow_score:.3f}  "
              f"(should be HIGH)")
        assert r_noise.flow_score < r_clean.flow_score, \
            "self-test failed: tampered region should score lower"
        print("OK self-test passed")
    else:
        img = cv2.imread(args.image)
        assert img is not None, f"could not load {args.image}"
        gfc = GuillocheFlowConsistency()
        full = [0.0, 0.0, 1.0, 1.0]
        # Run on whole image as a sanity check
        band = gfc.estimate_card_band(img)
        r = gfc.score_region(img, full, band)
        print(
            json.dumps(
                {
                    "band": band,
                    "flow_score": r.flow_score,
                    "in_e": r.inside_band_energy,
                    "out_e": r.outside_band_energy
                },
                indent=2))
