"""Fuse physical-retention, identity and material evidence conservatively."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from flux_gate import FluxDecision
from reflectance_scanner import ReflectanceResult


@dataclass(frozen=True)
class EvidenceDecision:
    status: str
    reason: str
    score_allowed: bool
    evidence_path: Optional[str] = None


class EvidenceEngine:
    def __init__(self, strong_conflict_quality: float = .82) -> None:
        self.strong_conflict_quality = strong_conflict_quality

    def evaluate(
        self,
        flux: FluxDecision,
        identity_verified: bool,
        groq_category: Optional[str] = None,
        material_family: Optional[str] = None,
        reflectance: Optional[ReflectanceResult] = None,
        evidence_path: Optional[str] = None,
    ) -> EvidenceDecision:
        if flux.status == "REJECTED":
            return EvidenceDecision("REJECTED", flux.reason, False, evidence_path)
        if flux.status != "RETAINED":
            return EvidenceDecision("UNCERTAIN", flux.reason or "flux_not_retained", False, evidence_path)
        if self._strong_conflict(groq_category, material_family, reflectance):
            return EvidenceDecision(
                "UNCERTAIN", "reflectance_conflicts_with_semantic_material", False, evidence_path
            )
        return EvidenceDecision(
            "ACCEPTED",
            "retention_confirmed" if identity_verified else "retention_confirmed_identity_missing",
            bool(identity_verified),
            evidence_path,
        )

    def _strong_conflict(self, category, material_family, result) -> bool:
        if (
            result is None or not result.valid or not result.calibrated
            or result.quality < self.strong_conflict_quality
        ):
            return False
        material = (material_family or "").strip().lower()
        # This is deliberately one-way and conservative. A high-quality sharp
        # specular response can veto a claim of raw food/leaf material, but a
        # diffuse response cannot by itself prove organic waste (paper is also
        # diffuse). Scanner v1 therefore never flips the category.
        semantic_organic = category == "organic" or material in {
            "food", "fruit", "vegetable", "leaf", "organic_matter"
        }
        return result.profile == "specular_smooth" and semantic_organic
