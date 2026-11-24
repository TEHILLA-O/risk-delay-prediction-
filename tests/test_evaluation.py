import numpy as np
import pandera.errors
import pytest

from evaluation.run_all import ece, mcnemar, paired_auc_diff
from evaluation.validation import validate
from train import generate_synthetic_projects


def test_generated_projects_pass_the_contract():
    validate(generate_synthetic_projects(500, 1))


@pytest.mark.parametrize(
    "column,value",
    [("team_size", -1.0), ("task_complexity", 11.0), ("delay_risk", 3), ("budget", np.nan)],
)
def test_contract_rejects_bad_values(column, value):
    df = generate_synthetic_projects(200, 2)
    df.loc[0, column] = value
    with pytest.raises(pandera.errors.SchemaErrors):
        validate(df)


def test_contract_rejects_unexpected_columns():
    df = generate_synthetic_projects(200, 3)
    df["actual_delay_days"] = 0.0  # an outcome column would leak the label
    with pytest.raises(pandera.errors.SchemaErrors):
        validate(df)


def test_ece_is_zero_for_perfectly_calibrated_bins():
    p = np.repeat([0.2, 0.8], 1000)
    y = np.concatenate([np.r_[np.ones(200), np.zeros(800)], np.r_[np.ones(800), np.zeros(200)]])
    assert ece(y, p) < 1e-9


def test_mcnemar_and_paired_auc_on_identical_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    assert mcnemar(y, p, p)["p_value"] == 1.0
    assert paired_auc_diff(y, p, p, n=50)["diff"] == 0.0
