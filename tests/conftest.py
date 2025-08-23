"""
Shared pytest fixtures and configuration for IceNet tests.
"""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Generator, Dict, Any, List
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import xarray as xr


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """
    Provides a temporary directory that is automatically cleaned up after the test.
    
    Yields:
        Path: Path to the temporary directory.
    """
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        if temp_path.exists():
            shutil.rmtree(temp_path)


@pytest.fixture
def temp_file(temp_dir: Path) -> Generator[Path, None, None]:
    """
    Provides a temporary file path within a temporary directory.
    
    Args:
        temp_dir: Temporary directory fixture.
    
    Yields:
        Path: Path to a temporary file.
    """
    temp_file_path = temp_dir / "test_file.txt"
    yield temp_file_path


@pytest.fixture
def sample_netcdf_file(temp_dir: Path) -> Path:
    """
    Creates a sample NetCDF file for testing.
    
    Args:
        temp_dir: Temporary directory fixture.
    
    Returns:
        Path: Path to the created NetCDF file.
    """
    file_path = temp_dir / "sample_data.nc"
    
    # Create sample data
    data = xr.Dataset(
        {
            "temperature": (["time", "lat", "lon"], np.random.randn(10, 5, 5)),
            "pressure": (["time", "lat", "lon"], np.random.randn(10, 5, 5)),
        },
        coords={
            "time": pd.date_range("2020-01-01", periods=10, freq="D"),
            "lat": np.linspace(-90, 90, 5),
            "lon": np.linspace(-180, 180, 5),
        },
        attrs={"description": "Sample NetCDF file for testing"},
    )
    
    data.to_netcdf(file_path)
    return file_path


@pytest.fixture
def sample_xarray_dataset() -> xr.Dataset:
    """
    Creates a sample xarray Dataset for testing.
    
    Returns:
        xr.Dataset: Sample xarray dataset.
    """
    return xr.Dataset(
        {
            "sea_ice_concentration": (["time", "y", "x"], np.random.rand(30, 100, 100)),
            "temperature": (["time", "y", "x"], np.random.randn(30, 100, 100) * 10 + 273.15),
        },
        coords={
            "time": pd.date_range("2020-01-01", periods=30, freq="D"),
            "y": np.arange(100),
            "x": np.arange(100),
        },
        attrs={
            "title": "Sample sea ice and temperature data",
            "source": "Test fixture",
        },
    )


@pytest.fixture
def sample_numpy_array() -> np.ndarray:
    """
    Creates a sample numpy array for testing.
    
    Returns:
        np.ndarray: Sample 3D numpy array.
    """
    return np.random.randn(10, 20, 30)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    """
    Creates a sample pandas DataFrame for testing.
    
    Returns:
        pd.DataFrame: Sample dataframe with various data types.
    """
    return pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=100, freq="D"),
        "value": np.random.randn(100),
        "category": np.random.choice(["A", "B", "C"], 100),
        "flag": np.random.choice([True, False], 100),
    })


@pytest.fixture
def mock_config() -> Dict[str, Any]:
    """
    Provides a mock configuration dictionary for testing.
    
    Returns:
        Dict[str, Any]: Mock configuration dictionary.
    """
    return {
        "data_dir": "/path/to/data",
        "output_dir": "/path/to/output",
        "model": {
            "name": "test_model",
            "epochs": 10,
            "batch_size": 32,
            "learning_rate": 0.001,
        },
        "preprocessing": {
            "normalize": True,
            "scale_factor": 1.0,
        },
        "features": ["temperature", "pressure", "wind_speed"],
        "target": "sea_ice_concentration",
    }


@pytest.fixture
def mock_model():
    """
    Creates a mock model object for testing.
    
    Returns:
        MagicMock: Mock model with common methods.
    """
    model = MagicMock()
    model.predict.return_value = np.random.randn(10, 1)
    model.fit.return_value = None
    model.evaluate.return_value = {"loss": 0.5, "accuracy": 0.95}
    model.save.return_value = None
    model.load.return_value = None
    return model


@pytest.fixture
def sample_file_list(temp_dir: Path) -> List[Path]:
    """
    Creates a list of sample files in a temporary directory.
    
    Args:
        temp_dir: Temporary directory fixture.
    
    Returns:
        List[Path]: List of created file paths.
    """
    files = []
    for i in range(5):
        file_path = temp_dir / f"file_{i}.txt"
        file_path.write_text(f"Content of file {i}")
        files.append(file_path)
    return files


@pytest.fixture
def mock_api_response():
    """
    Provides a mock API response for testing.
    
    Returns:
        Dict[str, Any]: Mock API response data.
    """
    return {
        "status": "success",
        "data": {
            "id": "12345",
            "timestamp": "2023-01-01T00:00:00Z",
            "values": [1.0, 2.0, 3.0, 4.0, 5.0],
            "metadata": {
                "source": "test",
                "version": "1.0.0",
            },
        },
        "message": "Data retrieved successfully",
    }


@pytest.fixture
def environment_variables(monkeypatch):
    """
    Sets up test environment variables.
    
    Args:
        monkeypatch: Pytest monkeypatch fixture.
    
    Returns:
        Dict[str, str]: Dictionary of set environment variables.
    """
    env_vars = {
        "TEST_DATA_DIR": "/test/data",
        "TEST_OUTPUT_DIR": "/test/output",
        "TEST_API_KEY": "test_key_123",
        "TEST_DEBUG": "true",
    }
    
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    
    return env_vars


@pytest.fixture(autouse=True)
def reset_environment(monkeypatch):
    """
    Automatically resets environment for each test.
    
    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    # Clear any test-specific environment variables
    test_env_vars = [k for k in os.environ.keys() if k.startswith("TEST_")]
    for var in test_env_vars:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def capture_logs(caplog):
    """
    Fixture to capture and provide access to log messages.
    
    Args:
        caplog: Pytest caplog fixture.
    
    Returns:
        caplog: Configured log capture fixture.
    """
    caplog.set_level("DEBUG")
    return caplog


@pytest.fixture
def benchmark_timer():
    """
    Simple timer fixture for basic performance testing.
    
    Yields:
        Dict[str, float]: Dictionary to store timing results.
    """
    import time
    
    timings = {}
    
    class Timer:
        def __init__(self, name: str):
            self.name = name
            self.start_time = None
        
        def __enter__(self):
            self.start_time = time.time()
            return self
        
        def __exit__(self, *args):
            elapsed = time.time() - self.start_time
            timings[self.name] = elapsed
    
    Timer.timings = timings
    yield Timer


@pytest.fixture
def sample_ice_data(temp_dir: Path) -> Path:
    """
    Creates sample sea ice concentration data for testing IceNet specific functionality.
    
    Args:
        temp_dir: Temporary directory fixture.
    
    Returns:
        Path: Path to the created ice data file.
    """
    file_path = temp_dir / "ice_concentration.nc"
    
    # Create realistic-looking ice concentration data
    data = xr.Dataset(
        {
            "sic": (["time", "yc", "xc"], np.random.rand(365, 432, 432)),
        },
        coords={
            "time": pd.date_range("2020-01-01", periods=365, freq="D"),
            "yc": np.arange(432),
            "xc": np.arange(432),
        },
        attrs={
            "title": "Sea Ice Concentration",
            "units": "fraction",
            "valid_range": [0.0, 1.0],
        },
    )
    
    data.to_netcdf(file_path)
    return file_path


# Markers for different test categories
def pytest_configure(config):
    """
    Register custom markers.
    
    Args:
        config: Pytest configuration object.
    """
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU"
    )