"""The JSON brain form: the numpy head must reproduce scikit-learn's probabilities, the
export must round-trip, and the pool loaders must read JSON. scikit-learn is a dev dependency here."""

import json
import pickle

import numpy as np
import pytest

sklearn = pytest.importorskip("sklearn")
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import FeatureUnion, Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from orchelio_core import confidence  # noqa: E402
from orchelio_core import dispatcher as disp  # noqa: E402

TEXTS = [
    "def add(a, b):\n    return a + b",
    "class Foo:\n    pass",
    "What is 12 * 7? Give the number.",
    "Solve for x: 3x + 4 = 19.",
    "Which planet is largest? A. Mars B. Jupiter",
    "Explain photosynthesis briefly.",
    "import os\nprint(os.getcwd())",
    "The mitochondria is the powerhouse of the cell.",
    "assert f(2) == 4",
    "Translate 'hello' to French.",
    "for i in range(3): print(i)",
    "How many legs does a spider have?",
]
LABELS = ["CODE", "CODE", "MATH", "MATH", "SCIENCE", "SCIENCE", "CODE", "SCIENCE", "CODE", "NLP", "CODE",
          "GENERAL"]


def _fit_pipeline(with_scaler=True):
    steps = [("feat", FeatureUnion([("fmt", disp.CodeFormatFeatures())]))]
    if with_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", LogisticRegression(C=1.0, max_iter=500)))
    pipe = Pipeline(steps)
    pipe.fit([disp.clean_text(t) for t in TEXTS], LABELS)
    return pipe


class TestLinearHead:
    def test_multinomial_matches_sklearn(self):
        pipe = _fit_pipeline()
        X = disp.CodeFormatFeatures().transform([disp.clean_text(t) for t in TEXTS])
        head = disp.LinearHead.from_sklearn(pipe.named_steps["clf"], pipe.named_steps["scaler"])
        Xs = pipe.named_steps["scaler"].transform(X)
        assert np.allclose(head.proba(X), pipe.named_steps["clf"].predict_proba(Xs), atol=1e-9)
        assert head.predict(X) == [str(c) for c in pipe.named_steps["clf"].predict(Xs)]

    def test_binary_matches_sklearn(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(60, 4))
        y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(X), y)
        head = disp.LinearHead.from_sklearn(clf, sc)
        assert np.allclose(head.proba(X), clf.predict_proba(sc.transform(X)), atol=1e-9)
        back = disp.LinearHead.from_json(json.loads(json.dumps(head.to_json())))
        assert np.allclose(back.proba(X), head.proba(X))

    def test_no_scaler(self):
        pipe = _fit_pipeline(with_scaler=False)
        X = disp.CodeFormatFeatures().transform([disp.clean_text(t) for t in TEXTS])
        head = disp.LinearHead.from_sklearn(pipe.named_steps["clf"])
        assert np.allclose(head.proba(X), pipe.named_steps["clf"].predict_proba(X), atol=1e-9)


class TestDispatcherExport:
    def test_export_and_load_json_gives_same_answers(self, tmp_path):
        pipe = _fit_pipeline()
        save_dict = {"pipeline": pipe, "labels": pipe.classes_, "type": "dispatcher_b1", "featurizer": "fmt",
                     "format_features": True, "holdout_accuracy": np.float64(0.9), "created": "2026-09-20",
                     "train_meta": {"rows": np.int64(12)}}
        js = disp.dispatcher_to_json(save_dict)
        assert js["format"] == "dispatcher_json_v1" and js["embedding"] is None and js["format_features"]
        assert js["meta"]["holdout_accuracy"] == 0.9 and "train_meta" not in js["meta"]
        p = tmp_path / "dispatcher.json"
        p.write_text(json.dumps(js))
        d = disp.load_dispatcher(p)
        ref = disp.Dispatcher(pipe, pipe.classes_)
        assert d.predict(TEXTS) == ref.predict(TEXTS)
        assert np.allclose(d.proba(TEXTS), ref.proba(TEXTS), atol=1e-9)
        assert d.labels == [str(c) for c in pipe.classes_]

    def test_pkl_form_still_loads(self, tmp_path):
        pipe = _fit_pipeline()
        p = tmp_path / "dispatcher.pkl"
        p.write_bytes(pickle.dumps({"pipeline": pipe, "labels": pipe.classes_}))
        d = disp.load_dispatcher(p)
        assert d.predict(TEXTS[:2]) == ["CODE", "CODE"]

    def test_unknown_format_rejected(self, tmp_path):
        p = tmp_path / "x.json"
        p.write_text(json.dumps({"format": "nope"}))
        with pytest.raises(ValueError, match="unknown dispatcher JSON format"):
            disp.load_dispatcher(p)


class TestConfGateExport:
    def test_scores_match_after_the_round_trip(self):
        """The JSON form of a confidence gate scores exactly like the scikit-learn pipeline it came from."""
        rng = np.random.default_rng(2)
        feats = confidence.FEATURE_NAMES
        X = rng.normal(size=(80, len(feats)))
        y = (X[:, 1] > 0).astype(int)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(X), y)
        spec = {"type": "conf_gate", "category": "MATH", "categories": ["MATH"], "format": "gen",
                "model": "Qwen3-1.7B", "esc": "Qwen3-8B", "features": feats, "scaler": sc, "clf": clf,
                "thetas": [{"id": "conf:x@0.90", "theta": np.float64(0.4), "esc_rate": 0.1,
                            "accuracy": 90.0}],
                "n_pool": np.int64(80)}
        js = confidence.conf_gate_to_json(spec)
        assert js["format"] == "conf_gate_json_v1" and "clf" not in js and js["thetas"][0]["theta"] == 0.4
        back = json.loads(json.dumps(js))
        rows = [dict(zip(spec["features"], x, strict=True)) for x in X[:10]]
        assert np.allclose(confidence.score_rows(spec, rows), confidence.score_rows(back, rows), atol=1e-9)
        assert abs(confidence.score(spec, rows[0]) - confidence.score(back, rows[0])) < 1e-9
