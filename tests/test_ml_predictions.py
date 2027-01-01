import numpy as np
import pandas as pd
import pytest

from ml.statistical_baseline import predict_anomalies
from ml.predict_isolation_forest import generate_predictions


def test_statistical_baseline_predicts_all_anomaly_rules():

    profile = {
        "trace_length_lower": 5,
        "trace_length_upper": 15,
        "unique_events_lower": 3,
        "unique_events_upper": 10,
        "unseen_events": ["E1"],
    }

    features = pd.DataFrame({
        "trace_length": [10, 2, 10, 10],
        "unique_event_count": [5, 5, 20, 5],
        "E1": [0, 0, 0, 1],
    })

    result = predict_anomalies(features, profile)

    assert result["anomaly_prediction"].tolist() == [
        "Normal",
        "Anomaly",
        "Anomaly",
        "Anomaly",
    ]

    assert result["anomaly_rule_count"].tolist() == [
        0, 1, 1, 1,
    ]

    assert result["flag_trace_length"].tolist() == [
        False, True, False, False,
    ]

    assert result["flag_unique_event_count"].tolist() == [
        False, False, True, False,
    ]

    assert result["flag_unseen_event"].tolist() == [
        False, False, False, True,
    ]


def test_statistical_baseline_rejects_missing_features():

    profile = {
        "trace_length_lower": 5,
        "trace_length_upper": 15,
        "unique_events_lower": 3,
        "unique_events_upper": 10,
        "unseen_events": [],
    }

    features = pd.DataFrame({
        "trace_length": [10],
    })

    with pytest.raises(
        ValueError,
        match="Missing prediction features",
    ):
        predict_anomalies(features, profile)


def test_isolation_forest_prediction_output():

    class FakeModel:

        def predict(self, features):
            return np.array([-1, 1, -1])

        def score_samples(self, features):
            return np.array([-0.9, -0.2, -0.7])

        def decision_function(self, features):
            return np.array([-0.4, 0.3, -0.1])

    features = pd.DataFrame({
        "trace_length": [10, 12, 8],
        "unique_event_count": [5, 6, 4],
    })

    metadata = pd.DataFrame({
        "BlockId": ["blk_001", "blk_002", "blk_003"],
    })

    result = generate_predictions(
        model=FakeModel(),
        X_test=features,
        metadata=metadata,
    )

    assert result["BlockId"].tolist() == [
        "blk_001",
        "blk_002",
        "blk_003",
    ]

    assert result["prediction"].tolist() == [
        "Anomaly",
        "Normal",
        "Anomaly",
    ]

    assert result["raw_prediction"].tolist() == [
        -1, 1, -1,
    ]

    assert result["anomaly_score"].tolist() == pytest.approx([
        0.9, 0.2, 0.7,
    ])

    assert result["decision_function"].tolist() == pytest.approx([
        -0.4, 0.3, -0.1,
    ])