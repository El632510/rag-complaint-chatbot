"""Unit tests for src.data_loader."""

from pathlib import Path

import pandas as pd
import pytest

from src.data_loader import DataLoadError, load_raw_complaints, save_dataframe


def test_load_raw_complaints_missing_file_raises(tmp_path):
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(DataLoadError):
        load_raw_complaints(path=missing_path)


def test_load_raw_complaints_empty_file_raises(tmp_path):
    empty_path = tmp_path / "empty.csv"
    empty_path.write_text("")
    with pytest.raises(DataLoadError):
        load_raw_complaints(path=empty_path)


def test_load_raw_complaints_reads_valid_csv(tmp_path):
    path = tmp_path / "complaints.csv"
    pd.DataFrame({"Product": ["Credit card"], "Consumer complaint narrative": ["a narrative"]}).to_csv(
        path, index=False
    )
    df = load_raw_complaints(path=path)
    assert len(df) == 1
    assert "Product" in df.columns


def test_save_dataframe_creates_parent_dirs(tmp_path):
    nested_path = tmp_path / "nested" / "dir" / "out.csv"
    df = pd.DataFrame({"a": [1, 2, 3]})
    save_dataframe(df, nested_path)
    assert nested_path.exists()
    reloaded = pd.read_csv(nested_path)
    assert len(reloaded) == 3


def test_save_dataframe_roundtrip_preserves_data(tmp_path):
    path = tmp_path / "roundtrip.csv"
    df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
    save_dataframe(df, path)
    reloaded = pd.read_csv(path)
    assert reloaded["x"].tolist() == [1, 2]
    assert reloaded["y"].tolist() == ["a", "b"]
