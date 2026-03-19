from __future__ import annotations

from pathlib import Path

import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter


DATASET_HANDLE = "dmahajanbe23/ai-job-replacement-and-skill-shift-dataset"
FILE_NAME = "ai_job_replacement_2020_2026_v2.csv"


def load_source_dataframe(file_path: str = FILE_NAME) -> pd.DataFrame:
    """Load the source dataset from KaggleHub using the Pandas adapter."""
    return kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        DATASET_HANDLE,
        file_path,
    )


def resolve_cached_csv_path() -> Path:
    """Return the KaggleHub cache location for the dataset CSV."""
    return (
        Path.home()
        / ".cache"
        / "kagglehub"
        / "datasets"
        / "dmahajanbe23"
        / "ai-job-replacement-and-skill-shift-dataset"
        / "versions"
        / "2"
        / FILE_NAME
    )
