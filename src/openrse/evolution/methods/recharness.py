"""Complete group evidence; deterministic credit and promotion belong to SearchPolicy."""
from openrse.contracts import EvidenceBundle, ResearchFeedback
from openrse.evolution.interfaces import EvidenceInput
from openrse.evolution.methods.evidence import DefaultEvidenceComposition
from openrse.methods import MethodServices


class GroupEvidence:
    def __init__(self, services: MethodServices):
        self.services = services

    def __call__(self, request: EvidenceInput) -> EvidenceBundle:
        bundle = DefaultEvidenceComposition(self.services)(request)
        group = self.services.store.get(f"recharness:group:{request.ctx.round_id}")
        if not group:
            raise ValueError("RecHarness reflection requires the complete measured group")
        bundle.result_feedback.append(ResearchFeedback(kind="result", summary="Shared-parent trial group",
            evidence=["result:" + row["result"]["experiment_id"] for row in group["trials"]], values=group))
        return bundle
