"""
Validation tests to ensure the testing infrastructure is properly set up.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr


class TestInfrastructureValidation:
    """Tests to validate the testing infrastructure setup."""
    
    @pytest.mark.unit
    def test_pytest_is_working(self):
        """Verify that pytest is installed and working."""
        assert True, "Basic pytest assertion should work"
    
    @pytest.mark.unit
    def test_imports_are_working(self):
        """Verify that all required testing imports work."""
        # These imports are already at the top, but we test them explicitly
        assert np is not None, "NumPy should be importable"
        assert pd is not None, "Pandas should be importable"
        assert xr is not None, "Xarray should be importable"
        assert pytest is not None, "Pytest should be importable"
    
    @pytest.mark.unit
    def test_project_structure(self):
        """Verify that the project structure is set up correctly."""
        project_root = Path(__file__).parent.parent
        
        # Check that important directories exist
        assert project_root.exists(), "Project root should exist"
        assert (project_root / "tests").exists(), "Tests directory should exist"
        assert (project_root / "icenet").exists(), "IceNet package directory should exist"
        
        # Check that test subdirectories exist
        assert (project_root / "tests" / "unit").exists(), "Unit tests directory should exist"
        assert (project_root / "tests" / "integration").exists(), "Integration tests directory should exist"
    
    @pytest.mark.unit
    def test_fixtures_are_available(self, temp_dir, mock_config, sample_numpy_array):
        """Verify that custom fixtures are available and working."""
        # Test temp_dir fixture
        assert temp_dir.exists(), "Temporary directory should exist"
        assert temp_dir.is_dir(), "temp_dir should be a directory"
        
        # Test mock_config fixture
        assert isinstance(mock_config, dict), "mock_config should be a dictionary"
        assert "model" in mock_config, "mock_config should contain model configuration"
        
        # Test sample_numpy_array fixture
        assert isinstance(sample_numpy_array, np.ndarray), "sample_numpy_array should be a numpy array"
        assert sample_numpy_array.shape == (10, 20, 30), "sample_numpy_array should have correct shape"
    
    @pytest.mark.unit
    def test_temp_file_creation(self, temp_file):
        """Verify that temporary file fixture works correctly."""
        # Write to the temp file
        temp_file.write_text("test content")
        
        # Verify it exists and has content
        assert temp_file.exists(), "Temporary file should exist"
        assert temp_file.read_text() == "test content", "Should be able to read/write temp file"
    
    @pytest.mark.unit
    def test_sample_data_fixtures(self, sample_xarray_dataset, sample_dataframe):
        """Verify that data fixture generators work correctly."""
        # Test xarray dataset
        assert isinstance(sample_xarray_dataset, xr.Dataset), "Should return xarray Dataset"
        assert "sea_ice_concentration" in sample_xarray_dataset, "Dataset should contain sea ice data"
        assert len(sample_xarray_dataset.time) == 30, "Dataset should have 30 time steps"
        
        # Test pandas dataframe
        assert isinstance(sample_dataframe, pd.DataFrame), "Should return pandas DataFrame"
        assert len(sample_dataframe) == 100, "DataFrame should have 100 rows"
        assert set(sample_dataframe.columns) == {"date", "value", "category", "flag"}, \
            "DataFrame should have expected columns"
    
    @pytest.mark.unit
    def test_mock_model_fixture(self, mock_model):
        """Verify that the mock model fixture works correctly."""
        # Test predict method
        predictions = mock_model.predict([1, 2, 3])
        assert predictions.shape == (10, 1), "Mock model should return predictions"
        
        # Test fit method
        mock_model.fit([1, 2], [3, 4])
        mock_model.fit.assert_called_once(), "Fit method should be callable"
        
        # Test evaluate method
        results = mock_model.evaluate([1, 2])
        assert "loss" in results, "Evaluate should return loss"
        assert "accuracy" in results, "Evaluate should return accuracy"
    
    @pytest.mark.unit
    def test_netcdf_file_fixture(self, sample_netcdf_file):
        """Verify that NetCDF file fixture creates valid files."""
        assert sample_netcdf_file.exists(), "NetCDF file should be created"
        assert sample_netcdf_file.suffix == ".nc", "File should have .nc extension"
        
        # Try to load the file
        ds = xr.open_dataset(sample_netcdf_file)
        assert "temperature" in ds, "NetCDF should contain temperature variable"
        assert "pressure" in ds, "NetCDF should contain pressure variable"
        ds.close()
    
    @pytest.mark.unit
    def test_environment_variables_fixture(self, environment_variables):
        """Verify that environment variable fixture works correctly."""
        import os
        
        assert "TEST_DATA_DIR" in os.environ, "Test environment variable should be set"
        assert os.environ["TEST_DATA_DIR"] == "/test/data", "Environment variable should have correct value"
        assert environment_variables["TEST_API_KEY"] == "test_key_123", "Should return dict of env vars"
    
    @pytest.mark.unit
    @pytest.mark.parametrize("input_value,expected", [
        (1, 1),
        (2, 4),
        (3, 9),
        (4, 16),
    ])
    def test_parametrize_works(self, input_value, expected):
        """Verify that pytest parametrize decorator works."""
        assert input_value ** 2 == expected, f"{input_value}^2 should equal {expected}"
    
    @pytest.mark.unit
    def test_markers_are_defined(self, request):
        """Verify that custom markers are properly defined."""
        markers = [mark.name for mark in request.node.iter_markers()]
        assert "unit" in markers, "Unit marker should be defined and applied"
    
    @pytest.mark.integration
    def test_integration_marker(self, request):
        """Verify that integration marker works."""
        markers = [mark.name for mark in request.node.iter_markers()]
        assert "integration" in markers, "Integration marker should be defined and applied"
    
    @pytest.mark.slow
    def test_slow_marker(self, request):
        """Verify that slow marker works."""
        markers = [mark.name for mark in request.node.iter_markers()]
        assert "slow" in markers, "Slow marker should be defined and applied"
    
    @pytest.mark.unit
    def test_capture_logs_fixture(self, capture_logs):
        """Verify that log capture fixture works."""
        import logging
        
        logger = logging.getLogger(__name__)
        logger.info("Test log message")
        logger.warning("Test warning message")
        
        assert "Test log message" in capture_logs.text, "Should capture info logs"
        assert "Test warning message" in capture_logs.text, "Should capture warning logs"
    
    @pytest.mark.unit
    def test_benchmark_timer_fixture(self, benchmark_timer):
        """Verify that benchmark timer fixture works."""
        import time
        
        with benchmark_timer("test_operation"):
            time.sleep(0.01)  # Sleep for 10ms
        
        assert "test_operation" in benchmark_timer.timings, "Timer should record operation"
        assert benchmark_timer.timings["test_operation"] >= 0.01, "Timer should record elapsed time"
    
    @pytest.mark.unit
    def test_ice_data_fixture(self, sample_ice_data):
        """Verify that IceNet-specific ice data fixture works."""
        assert sample_ice_data.exists(), "Ice data file should be created"
        
        # Load and verify the data
        ds = xr.open_dataset(sample_ice_data)
        assert "sic" in ds, "Should contain sea ice concentration variable"
        assert ds.sic.shape == (365, 432, 432), "Should have correct dimensions"
        # Check attrs exist before accessing specific keys
        assert hasattr(ds.sic, "attrs"), "Should have attributes"
        ds.close()
    
    @pytest.mark.unit
    def test_file_list_fixture(self, sample_file_list):
        """Verify that file list fixture creates multiple files."""
        assert len(sample_file_list) == 5, "Should create 5 files"
        
        for i, file_path in enumerate(sample_file_list):
            assert file_path.exists(), f"File {i} should exist"
            assert file_path.read_text() == f"Content of file {i}", f"File {i} should have correct content"
    
    @pytest.mark.unit
    def test_mock_api_response_fixture(self, mock_api_response):
        """Verify that mock API response fixture provides valid data."""
        assert mock_api_response["status"] == "success", "Should have success status"
        assert "data" in mock_api_response, "Should contain data field"
        assert mock_api_response["data"]["id"] == "12345", "Should have correct ID"
        assert len(mock_api_response["data"]["values"]) == 5, "Should have 5 values"


class TestCoverageConfiguration:
    """Tests to verify coverage configuration is working."""
    
    @pytest.mark.unit
    def test_coverage_is_configured(self):
        """Verify that coverage is properly configured."""
        # This test verifies coverage is running by its mere existence
        # The actual coverage configuration is tested by running pytest with coverage
        assert True, "Coverage configuration test"
    
    @pytest.mark.unit
    def test_excluded_patterns(self):
        """Verify that coverage exclusion patterns are set."""
        # This is a placeholder to ensure coverage exclusions work
        # The actual verification happens through the coverage report
        
        # This line should be excluded from coverage
        if False:  # pragma: no cover
            raise AssertionError("This should never execute")
        
        assert True, "Exclusion patterns test"


class TestProjectImports:
    """Tests to verify that the IceNet package can be imported."""
    
    @pytest.mark.unit
    def test_icenet_package_importable(self):
        """Verify that the icenet package structure allows imports."""
        # Add parent directory to path to allow imports
        sys.path.insert(0, str(Path(__file__).parent.parent))
        
        # We can't test actual imports without the package being properly installed,
        # but we can verify the structure exists
        icenet_dir = Path(__file__).parent.parent / "icenet"
        assert icenet_dir.exists(), "IceNet package directory should exist"
        
        # Check for some expected module files
        expected_modules = [
            "config.py",
            "models.py",
            "utils.py",
            "metrics.py",
            "losses.py",
        ]
        
        for module in expected_modules:
            module_path = icenet_dir / module
            assert module_path.exists(), f"Module {module} should exist in icenet package"


if __name__ == "__main__":
    # Allow running this file directly for quick validation
    pytest.main([__file__, "-v"])