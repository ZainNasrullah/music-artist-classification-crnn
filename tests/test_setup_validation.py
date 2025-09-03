"""
Validation tests to verify the testing infrastructure setup.
These tests ensure that pytest, fixtures, and coverage work correctly.
"""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path


class TestSetupValidation:
    """Test class to validate the testing infrastructure."""
    
    def test_pytest_working(self):
        """Test that pytest is working correctly."""
        assert True, "pytest is working!"
    
    def test_fixtures_available(self, sample_audio_data, sample_spectrogram, 
                               sample_features, sample_labels):
        """Test that all fixtures are available and working."""
        # Test audio data fixture
        assert isinstance(sample_audio_data, np.ndarray)
        assert sample_audio_data.dtype == np.float32
        assert len(sample_audio_data) > 0
        
        # Test spectrogram fixture  
        assert isinstance(sample_spectrogram, np.ndarray)
        assert sample_spectrogram.ndim == 2
        assert sample_spectrogram.shape == (128, 100)
        
        # Test features fixture
        assert isinstance(sample_features, np.ndarray)
        assert sample_features.ndim == 3
        assert sample_features.shape == (32, 100, 128)
        
        # Test labels fixture
        assert isinstance(sample_labels, np.ndarray)
        assert len(sample_labels) == 32
        assert np.all((sample_labels >= 0) & (sample_labels < 20))
    
    def test_dataframe_fixture(self, sample_dataframe):
        """Test the pandas DataFrame fixture."""
        assert isinstance(sample_dataframe, pd.DataFrame)
        assert len(sample_dataframe) == 30
        assert 'artist' in sample_dataframe.columns
        assert 'track' in sample_dataframe.columns
        assert 'features' in sample_dataframe.columns
        assert 'label' in sample_dataframe.columns
    
    def test_temp_dir_fixture(self, temp_dir):
        """Test the temporary directory fixture."""
        assert isinstance(temp_dir, Path)
        assert temp_dir.exists()
        assert temp_dir.is_dir()
        
        # Test we can create files in temp dir
        test_file = temp_dir / "test_file.txt"
        test_file.write_text("test content")
        assert test_file.exists()
        assert test_file.read_text() == "test content"
    
    def test_mock_keras_model(self, mock_keras_model):
        """Test the mock Keras model fixture."""
        # Test that mock model has expected methods
        assert hasattr(mock_keras_model, 'fit')
        assert hasattr(mock_keras_model, 'predict')
        assert hasattr(mock_keras_model, 'evaluate')
        assert hasattr(mock_keras_model, 'save')
        
        # Test that methods return expected types
        predictions = mock_keras_model.predict(np.random.randn(32, 100, 128))
        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (32, 20)
    
    def test_config_fixture(self, sample_config):
        """Test the configuration fixture."""
        assert isinstance(sample_config, dict)
        assert 'model' in sample_config
        assert 'training' in sample_config
        assert 'data' in sample_config
        
        # Test model config
        model_config = sample_config['model']
        assert model_config['input_shape'] == (100, 128)
        assert model_config['num_classes'] == 20
        
    def test_metrics_fixture(self, sample_metrics):
        """Test the metrics fixture."""
        assert isinstance(sample_metrics, dict)
        expected_keys = ['accuracy', 'precision', 'recall', 'f1_score', 'confusion_matrix']
        for key in expected_keys:
            assert key in sample_metrics
        
        # Test that confusion matrix has correct shape (20x20 for 20 artists)
        assert sample_metrics['confusion_matrix'].shape == (20, 20)

    def test_mock_file_system(self, mock_file_system):
        """Test the mock file system fixture."""
        assert 'data_dir' in mock_file_system
        assert 'temp_dir' in mock_file_system
        
        data_dir = mock_file_system['data_dir']
        assert data_dir.exists()
        assert data_dir.is_dir()
        
        # Check that mock artists and tracks were created
        artist_dirs = list(data_dir.iterdir())
        assert len(artist_dirs) == 3  # Artist_A, Artist_B, Artist_C
        
        for artist_dir in artist_dirs:
            tracks = list(artist_dir.glob("*.wav"))
            assert len(tracks) == 5  # 5 tracks per artist


class TestMarkers:
    """Test that custom pytest markers work correctly."""
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test the unit marker."""
        assert True
    
    @pytest.mark.integration  
    def test_integration_marker(self):
        """Test the integration marker."""
        assert True
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test the slow marker."""
        assert True


class TestNumpyAndPandas:
    """Test that numpy and pandas work correctly in the test environment."""
    
    def test_numpy_operations(self):
        """Test basic numpy operations."""
        arr = np.random.randn(100, 50)
        assert arr.shape == (100, 50)
        assert arr.dtype == np.float64
        
        # Test some operations
        mean_val = np.mean(arr)
        assert isinstance(mean_val, (float, np.floating))
        
        reshaped = arr.reshape(50, 100)
        assert reshaped.shape == (50, 100)
    
    def test_pandas_operations(self):
        """Test basic pandas operations."""
        df = pd.DataFrame({
            'A': range(10),
            'B': np.random.randn(10),
            'C': ['test'] * 10
        })
        
        assert len(df) == 10
        assert list(df.columns) == ['A', 'B', 'C']
        assert df['A'].dtype == 'int64'
        assert df['C'].dtype == 'object'
        
        # Test some operations
        filtered = df[df['A'] > 5]
        assert len(filtered) == 4