"""
Shared pytest fixtures for the music artist classification project.
"""
import os
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import pytest
import numpy as np
import pandas as pd


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path, ignore_errors=True)


@pytest.fixture
def sample_audio_data():
    """Create sample audio data for testing."""
    # Create fake audio data - typically librosa loads audio as 1D numpy array
    duration = 1.0  # 1 second
    sample_rate = 22050  # Common sample rate for music
    samples = int(duration * sample_rate)
    return np.random.randn(samples).astype(np.float32)


@pytest.fixture
def sample_spectrogram():
    """Create a sample spectrogram for testing."""
    # Typical spectrogram shape: (n_mels, time_frames)
    n_mels = 128
    time_frames = 100
    return np.random.randn(n_mels, time_frames).astype(np.float32)


@pytest.fixture
def sample_features():
    """Create sample features array for testing."""
    # Common shape for CRNN input: (batch_size, time_steps, features)
    batch_size = 32
    time_steps = 100
    n_features = 128
    return np.random.randn(batch_size, time_steps, n_features).astype(np.float32)


@pytest.fixture
def sample_labels():
    """Create sample labels for testing."""
    # For multi-class classification
    num_samples = 32
    num_classes = 20  # artist20 dataset has 20 artists
    return np.random.randint(0, num_classes, size=num_samples)


@pytest.fixture
def sample_dataframe():
    """Create a sample pandas DataFrame for testing."""
    data = {
        'artist': ['Artist_A', 'Artist_B', 'Artist_C'] * 10,
        'track': [f'Track_{i}' for i in range(30)],
        'features': [np.random.randn(128).tolist() for _ in range(30)],
        'label': [0, 1, 2] * 10
    }
    return pd.DataFrame(data)


@pytest.fixture
def mock_keras_model():
    """Create a mock Keras model for testing."""
    mock_model = Mock()
    mock_model.fit.return_value = Mock()
    mock_model.predict.return_value = np.random.randn(32, 20)  # 32 samples, 20 classes
    mock_model.evaluate.return_value = [0.5, 0.8]  # [loss, accuracy]
    mock_model.save.return_value = None
    return mock_model


@pytest.fixture
def mock_librosa():
    """Mock librosa functions for testing."""
    with patch('librosa.load') as mock_load, \
         patch('librosa.feature.melspectrogram') as mock_melspec, \
         patch('librosa.power_to_db') as mock_power_to_db:
        
        # Mock audio loading
        mock_load.return_value = (np.random.randn(22050), 22050)
        
        # Mock spectrogram generation  
        mock_melspec.return_value = np.random.randn(128, 100)
        
        # Mock power to db conversion
        mock_power_to_db.return_value = np.random.randn(128, 100)
        
        yield {
            'load': mock_load,
            'melspectrogram': mock_melspec,
            'power_to_db': mock_power_to_db
        }


@pytest.fixture
def sample_config():
    """Create a sample configuration dictionary for testing."""
    return {
        'model': {
            'input_shape': (100, 128),
            'num_classes': 20,
            'conv_filters': [32, 64, 128],
            'lstm_units': 128,
            'dropout_rate': 0.3
        },
        'training': {
            'batch_size': 32,
            'epochs': 100,
            'learning_rate': 0.001,
            'validation_split': 0.2
        },
        'data': {
            'audio_length': 10,  # seconds
            'sample_rate': 22050,
            'n_mels': 128,
            'hop_length': 512
        }
    }


@pytest.fixture
def mock_tensorflow():
    """Mock TensorFlow/Keras imports for testing."""
    with patch.dict('sys.modules', {
        'tensorflow': Mock(),
        'tensorflow.keras': Mock(),
        'keras': Mock()
    }):
        yield


@pytest.fixture(autouse=True)
def cleanup_files():
    """Automatically clean up any test files created during tests."""
    yield
    # Clean up common test artifacts
    test_files = [
        'test_model.h5',
        'test_weights.h5',
        'test_config.json',
        'test_results.csv'
    ]
    for file in test_files:
        if os.path.exists(file):
            os.remove(file)


@pytest.fixture
def mock_file_system(temp_dir):
    """Create a mock file system structure for testing."""
    # Create sample directory structure
    data_dir = temp_dir / "data"
    data_dir.mkdir()
    
    # Create sample audio files (empty files for testing)
    for artist in ['Artist_A', 'Artist_B', 'Artist_C']:
        artist_dir = data_dir / artist
        artist_dir.mkdir()
        for i in range(5):
            (artist_dir / f"track_{i}.wav").touch()
    
    return {
        'data_dir': data_dir,
        'temp_dir': temp_dir
    }


@pytest.fixture
def sample_metrics():
    """Create sample evaluation metrics for testing."""
    return {
        'accuracy': 0.85,
        'precision': 0.83,
        'recall': 0.82,
        'f1_score': 0.825,
        'confusion_matrix': np.random.randint(0, 10, size=(20, 20))
    }