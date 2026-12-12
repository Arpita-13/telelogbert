"""TF-IDF + Logistic Regression baseline (classical, no deep learning)."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


class TfidfLR:
    def __init__(self, formulation: str, n_faults: int, ngram_max: int = 2, max_features: int = 50000,
                 C: float = 4.0, seed: int = 42):
        self.formulation = formulation
        self.n_faults = n_faults
        self.vec = TfidfVectorizer(token_pattern=r"[^\s]+", lowercase=False,
                                   ngram_range=(1, ngram_max), max_features=max_features, sublinear_tf=True)
        lr = dict(C=C, max_iter=2000, class_weight="balanced", random_state=seed)
        self.anom = LogisticRegression(**lr)
        if formulation == "multilabel":
            self.fault = OneVsRestClassifier(LogisticRegression(**lr))
        else:
            self.fault = LogisticRegression(**lr)

    def fit(self, texts, y_anom, y_faults, y_primary):
        X = self.vec.fit_transform(texts)
        self.anom.fit(X, y_anom)
        self.fault.fit(X, y_faults if self.formulation == "multilabel" else y_primary)
        return self

    def predict_proba(self, texts) -> dict:
        X = self.vec.transform(texts)
        anom = self.anom.predict_proba(X)[:, 1]
        if self.formulation == "multilabel":
            fault = self.fault.predict_proba(X)
            return {"anom": anom, "fault": fault, "mc": None}
        p = self.fault.predict_proba(X)
        mc = np.zeros((X.shape[0], self.n_faults + 1))
        mc[:, self.fault.classes_] = p
        return {"anom": anom, "fault": mc[:, 1:], "mc": mc}

    def n_params(self) -> int:
        n = self.anom.coef_.size
        ests = self.fault.estimators_ if hasattr(self.fault, "estimators_") else [self.fault]
        return int(n + sum(e.coef_.size for e in ests))
