"""Data contract for project rows, checked with pandera before any training."""

from __future__ import annotations

import pandera.pandas as pa

PROJECT_SCHEMA = pa.DataFrameSchema(
    {
        "team_size": pa.Column(float, pa.Check.in_range(1, 500), nullable=False),
        "deadline_days": pa.Column(float, pa.Check.in_range(1, 3650), nullable=False),
        "budget": pa.Column(float, pa.Check.gt(0), nullable=False),
        "task_complexity": pa.Column(float, pa.Check.in_range(1, 10), nullable=False),
        "dependencies_count": pa.Column(float, pa.Check.in_range(0, 1000), nullable=False),
        "delay_risk": pa.Column(int, pa.Check.isin([0, 1]), nullable=False),
    },
    checks=[
        pa.Check(lambda df: ~df.duplicated().any(), error="duplicate rows"),
        pa.Check(lambda df: df["delay_risk"].nunique() == 2, error="both classes must be present"),
    ],
    strict=True,
    coerce=True,
)


def validate(df):
    """Return the validated frame or raise ``pandera.errors.SchemaErrors`` listing every failure."""
    return PROJECT_SCHEMA.validate(df, lazy=True)
