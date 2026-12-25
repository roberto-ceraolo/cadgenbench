"""Edit match: was the requested change made, and was the rest left alone?

Both questions are asked of faces, so neither depends on how much volume the
edit moves. With input ``I``, ground truth ``G`` and candidate ``C``:

- **achieved**: the share of faces the edit adds (in G, not in I) that C has, or
  the share it removes (in I, not in G) that C lacks, whichever is lower.
  Tearing out the old feature without building the new one earns nothing.
- **preserved**: of the faces the edit leaves alone (in both), the share still
  in C, diluted by faces C has that are in neither part.

The score is ``achieved * preserved``: returning the input unchanged scores
exactly 0 and the ground truth scores 1, with no baseline to precompute.

Reported next to the CAD Score (``result.json["edit_metrics"]["local"]``) and
not weighted into it.
"""
from __future__ import annotations

from dataclasses import dataclass

from cadgenbench.eval.faces import FacedPart
from cadgenbench.eval.feature_match import TOLERANCE_FRACTION, present


@dataclass(frozen=True)
class EditMatch:
    """Outcome of one edit. ``n_changed`` and ``n_kept`` count faces."""

    achieved: float
    preserved: float
    n_changed: int
    n_kept: int

    @property
    def score(self) -> float:
        return self.achieved * self.preserved

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "achieved": round(self.achieved, 4),
            "preserved": round(self.preserved, 4),
            "n_changed": self.n_changed,
            "n_kept": self.n_kept,
        }


def edit_match(candidate: FacedPart, original: FacedPart, reference: FacedPart) -> EditMatch:
    """Score *candidate* as an edit of *original* towards *reference*.

    All three parts must share one frame.

    Raises:
        ValueError: The edit changes no face by more than the tolerance, so it
            cannot be scored.
    """
    tolerance = TOLERANCE_FRACTION * reference.diagonal
    in_original = present(reference.faces, original, tolerance)
    in_reference = present(original.faces, reference, tolerance)
    added = [f for f, old in zip(reference.faces, in_original) if not old]
    kept = [f for f, old in zip(reference.faces, in_original) if old]
    removed = [f for f, stays in zip(original.faces, in_reference) if not stays]
    n_changed = len(added) + len(removed)
    if n_changed == 0:
        raise ValueError("the edit changes no face beyond the matching tolerance")

    n_built = int(sum(present(added, candidate, tolerance)))
    n_gone = int(sum(~present(removed, candidate, tolerance)))
    shares = [n / len(f) for n, f in ((n_built, added), (n_gone, removed)) if f]
    survived = int(sum(present(kept, candidate, tolerance)))
    stray = int(sum(
        ~present(candidate.faces, reference, tolerance)
        & ~present(candidate.faces, original, tolerance)
    ))
    # A stray face standing in for one that should have been built, or for a kept
    # one that was damaged, is already paid for. Only the surplus counts here.
    stray = max(0, stray - (len(added) - n_built) - (len(kept) - survived))
    denominator = len(kept) + stray
    return EditMatch(
        achieved=min(shares),
        preserved=survived / denominator if denominator else 1.0,
        n_changed=n_changed,
        n_kept=len(kept),
    )
