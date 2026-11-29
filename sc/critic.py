from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from sc.cwt_features import _motif_mask
from sc.student import DONOR_SPAN, SPLICE_ROLES, splice_sites

OFFSETS = np.arange(-DONOR_SPAN, DONOR_SPAN + 1)
MOTIFS = {
    "donor": (
        np.array([[2, 3], [2, 1], [0, 3]], np.uint8),
        np.array([2, 2, 2], np.int64),
        0,
    ),
    "acceptor": (
        np.array([[0, 2], [0, 1]], np.uint8),
        np.array([2, 2], np.int64),
        1,
    ),
}


@dataclass(slots=True)
class RoleModel:
    role: str
    classifier: LinearDiscriminantAnalysis | None


@dataclass(slots=True)
class Evidence:
    score: np.ndarray
    candidate: np.ndarray


class SpliceCritic:
    def __init__(self, bank, length: int, models):
        self.evidence = {}
        for orientation in (0, 1):
            for role, evidence in _score(bank, orientation, length, models).items():
                self.evidence[orientation, role] = evidence


def _candidates(bank, orientation: int, length: int, role: str) -> np.ndarray:
    codes = bank.codes if orientation == 0 else bank.reverse_codes
    motifs, lengths, shift = MOTIFS[role]
    positions = np.flatnonzero(_motif_mask(codes, motifs, lengths)) + shift
    return positions[positions < length]


def _window_features(bank, groups, orientation: int):
    expanded = [(group[:, None] + OFFSETS[None, :]).ravel() for group in groups]
    features = bank.gather_groups(expanded, orientation)
    return [f.reshape(group.size, -1) for f, group in zip(features, groups)]


def _score(bank, orientation: int, length: int, models) -> dict[str, Evidence]:
    groups = [_candidates(bank, orientation, length, role) for role in SPLICE_ROLES]
    features = _window_features(bank, groups, orientation)
    evidence = {}
    for role, candidates, f in zip(SPLICE_ROLES, groups, features):
        score = np.zeros(length, np.float32)
        candidate = np.zeros(length, bool)
        model = models[role]
        if model.classifier is not None and candidates.size:
            score[candidates] = model.classifier.decision_function(f).astype(np.float32)
            candidate[candidates] = True
        evidence[role] = Evidence(score, candidate)
    return evidence


def role_models(transcripts_by_seqid, banks, views_by_seqid) -> dict[str, RoleModel]:
    pooled = {role: [] for role in SPLICE_ROLES}
    for seqid, bank in banks.items():
        length = views_by_seqid[seqid][0].shape[0]
        transcripts = transcripts_by_seqid.get(seqid, [])
        minimum = min((t.score for t in transcripts), default=0.0)
        sites = splice_sites([t for t in transcripts if t.score > minimum], length)
        for orientation in (0, 1):
            groups = []
            roles = []
            for role in SPLICE_ROLES:
                anchors = np.fromiter(sorted(sites[orientation, role]), np.int64)
                candidates = _candidates(bank, orientation, length, role)
                negatives = np.setdiff1d(candidates, anchors)
                if not anchors.size or not negatives.size:
                    continue
                step = max(1, negatives.size // anchors.size)
                groups.append(anchors)
                groups.append(negatives[::step])
                roles.append(role)
            if not groups:
                continue
            features = _window_features(bank, groups, orientation)
            for index, role in enumerate(roles):
                pooled[role].append((features[2 * index], features[2 * index + 1]))
    return {role: _fit_role(role, pooled[role]) for role in SPLICE_ROLES}


def _fit_role(role: str, groups) -> RoleModel:
    positives = [p for p, _ in groups]
    negatives = [n for _, n in groups]
    if not positives or not negatives:
        return RoleModel(role, None)
    x = np.concatenate(positives + negatives)
    y = np.concatenate(
        [
            np.ones(sum(len(p) for p in positives)),
            np.zeros(sum(len(n) for n in negatives)),
        ]
    )
    classifier = LinearDiscriminantAnalysis(priors=[0.5, 0.5])
    classifier.fit(x, y)
    return RoleModel(role, classifier)
