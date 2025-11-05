"""
Unit tests for embedding functionality.
Tests embedding shape and determinism.
"""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Import functions from embedlab
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from embedlab import load_embedding_model, load_image, extract_embeddings


@pytest.fixture
def temp_image_dir():
    """Create a temporary directory with test images."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create simple test images (solid colors)
        for i in range(3):
            img = Image.new('RGB', (224, 224), color=(i*80, i*50, i*100))
            img.save(tmpdir / f'test_image_{i}.png')

        yield tmpdir


@pytest.fixture
def temp_output_dir():
    """Create a temporary directory for output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def test_embedding_shape(temp_image_dir):
    """Test that embeddings have the correct shape."""
    # Load model
    model, transform = load_embedding_model()

    # Load a test image
    test_image_path = list(temp_image_dir.glob('*.png'))[0]
    image_tensor = load_image(test_image_path, transform)

    # Extract embedding
    image_batch = image_tensor.unsqueeze(0)
    embedding = extract_embeddings(model, image_batch)

    # Check shape: should be (1, 512) for ResNet18
    assert embedding.shape == (1, 512), f"Expected shape (1, 512), got {embedding.shape}"

    # Check that embedding is normalized (unit vector)
    norm = np.linalg.norm(embedding[0])
    assert np.isclose(norm, 1.0, atol=1e-6), f"Embedding should be normalized, norm={norm}"


def test_embedding_determinism(temp_image_dir):
    """Test that embeddings are deterministic with fixed seed."""
    # Load model twice
    model1, transform1 = load_embedding_model()
    model2, transform2 = load_embedding_model()

    # Load the same test image
    test_image_path = list(temp_image_dir.glob('*.png'))[0]

    # Extract embeddings twice
    image_tensor1 = load_image(test_image_path, transform1)
    image_batch1 = image_tensor1.unsqueeze(0)
    embedding1 = extract_embeddings(model1, image_batch1)

    image_tensor2 = load_image(test_image_path, transform2)
    image_batch2 = image_tensor2.unsqueeze(0)
    embedding2 = extract_embeddings(model2, image_batch2)

    # Embeddings should be identical (deterministic)
    assert np.allclose(embedding1, embedding2, atol=1e-6), \
        "Embeddings should be deterministic with fixed seed"


def test_multiple_images_shape(temp_image_dir):
    """Test embedding shape for multiple images."""
    model, transform = load_embedding_model()

    # Load all test images
    image_paths = sorted(temp_image_dir.glob('*.png'))
    embeddings_list = []

    for img_path in image_paths:
        img_tensor = load_image(img_path, transform)
        img_batch = img_tensor.unsqueeze(0)
        embedding = extract_embeddings(model, img_batch)
        embeddings_list.append(embedding[0])

    # Stack all embeddings
    all_embeddings = np.array(embeddings_list)

    # Check shape: should be (3, 512)
    assert all_embeddings.shape == (3, 512), \
        f"Expected shape (3, 512), got {all_embeddings.shape}"

    # Check all embeddings are normalized
    norms = np.linalg.norm(all_embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), \
        "All embeddings should be normalized"
