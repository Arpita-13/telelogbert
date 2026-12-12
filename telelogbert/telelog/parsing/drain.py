"""
Drain log parser (He et al., ICWS 2017) - compact, dependency-free implementation.

Fixed-depth prefix tree:  root -> [#tokens] -> token_1 -> ... -> token_d -> clusters
A line joins the most similar cluster in its leaf if similarity >= sim_th,
otherwise it starts a new cluster. Differing positions become <*>.

Also implements Grouping Accuracy (GA; Zhu et al., ICSE-SEIP 2019), using the
generator's ground-truth template ids, so parser quality can be reported.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence

WILDCARD = "<*>"


class LogCluster:
    __slots__ = ("template", "size", "cid")

    def __init__(self, tokens: List[str], cid: int):
        self.template = list(tokens)
        self.size = 1
        self.cid = cid

    def text(self) -> str:
        return " ".join(self.template)


def _is_variable(tok: str) -> bool:
    return any(c.isdigit() for c in tok) or (tok.startswith("<") and tok.endswith(">"))


class Drain:
    def __init__(self, depth: int = 4, sim_th: float = 0.5, max_children: int = 100):
        assert depth >= 3
        self.max_depth = depth - 2
        self.sim_th = sim_th
        self.max_children = max_children
        self.root: Dict = {}
        self.clusters: List[LogCluster] = []

    # ------------------------------------------------------------------ internals
    def _leaf(self, tokens: List[str], create: bool):
        node = self.root.setdefault(len(tokens), {}) if create else self.root.get(len(tokens))
        if node is None:
            return None
        for tok in tokens[: self.max_depth]:
            key = WILDCARD if _is_variable(tok) else tok
            children = node.get("children")
            if children is None:
                if not create:
                    return None
                children = node["children"] = {}
            if key not in children:
                if not create:
                    if WILDCARD not in children:
                        return None
                    key = WILDCARD
                elif len(children) >= self.max_children:
                    key = WILDCARD
            node = children.setdefault(key, {}) if create else children[key]
        return node.setdefault("clusters", []) if create else node.get("clusters", [])

    @staticmethod
    def _sim(template: List[str], tokens: List[str]):
        same, params = 0, 0
        for a, b in zip(template, tokens):
            if a == WILDCARD:
                params += 1
            elif a == b:
                same += 1
        return same / max(1, len(tokens)), params

    def _best(self, clusters: List[LogCluster], tokens: List[str]):
        best, best_sim, best_params = None, -1.0, -1
        for c in clusters:
            s, p = self._sim(c.template, tokens)
            if s > best_sim or (s == best_sim and p > best_params):
                best, best_sim, best_params = c, s, p
        return best, best_sim

    # ------------------------------------------------------------------ API
    def add(self, content: str) -> int:
        tokens = content.split()
        clusters = self._leaf(tokens, create=True)
        best, sim = self._best(clusters, tokens)
        if best is not None and sim >= self.sim_th:
            best.template = [a if a == b else WILDCARD for a, b in zip(best.template, tokens)]
            best.size += 1
            return best.cid
        c = LogCluster(tokens, len(self.clusters))
        clusters.append(c)
        self.clusters.append(c)
        return c.cid

    def match(self, content: str) -> int:
        """Match without updating the tree; -1 if no cluster fits."""
        tokens = content.split()
        clusters = self._leaf(tokens, create=False)
        if not clusters:
            return -1
        best, sim = self._best(clusters, tokens)
        return best.cid if best is not None and sim >= self.sim_th else -1

    def template(self, cid: int) -> str:
        return self.clusters[cid].text() if cid >= 0 else ""


def grouping_accuracy(gt_keys: Sequence[str], pred_ids: Sequence[int]) -> float:
    """GA: fraction of lines whose predicted group equals exactly one ground-truth group."""
    gt_groups, pred_groups = defaultdict(set), defaultdict(set)
    for i, (g, p) in enumerate(zip(gt_keys, pred_ids)):
        gt_groups[g].add(i)
        pred_groups[p].add(i)
    gt_of = {i: g for g, idx in gt_groups.items() for i in idx}
    correct = 0
    for p, idx in pred_groups.items():
        g = gt_of[next(iter(idx))]
        if gt_groups[g] == idx:
            correct += len(idx)
    return correct / max(1, len(gt_keys))
