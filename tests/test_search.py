"""
Unit tests for search functionality.
Tests search ranking stability.
"""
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
def synthetic_embeddings():
    """Create synthetic normalized embeddings for testing."""
    # Create 5 embeddings with known similarities
    np.random.seed(42)

    # Base embedding
    base = np.random.randn(512)
    base = base / np.linalg.norm(base)

    # Similar embeddings (small noise added)
    similar1 = base + np.random.randn(512) * 0.1
    similar1 = similar1 / np.linalg.norm(similar1)

    similar2 = base + np.random.randn(512) * 0.2
    similar2 = similar2 / np.linalg.norm(similar2)

    # Different embedding
    different = np.random.randn(512)
    different = different / np.linalg.norm(different)

    embeddings = np.array([base, similar1, similar2, different])

    return embeddings


def test_search_ranking_stability(synthetic_embeddings):
    """Test that search ranking is stable on synthetic data."""
    # Query is the base embedding
    query = synthetic_embeddings[0]

    # Compute similarities
    similarities = np.dot(synthetic_embeddings, query)

    # Get top-3 results
    top_k_indices = np.argsort(similarities)[::-1][:3]

    # The ranking should be: 0 (self), 1 (most similar), 2 (second most similar)
    # Index 3 (different) should not be in top-3
    assert 0 in top_k_indices, "Query itself should be in top results"
    assert 1 in top_k_indices, "Most similar should be in top results"
    assert 2 in top_k_indices, "Second similar should be in top results"
    assert 3 not in top_k_indices, "Different embedding should not be in top-3"

    # Check ranking order
    assert top_k_indices[0] == 0, "Query should be most similar to itself"
    assert similarities[top_k_indices[0]] >= similarities[top_k_indices[1]], \
        "Results should be sorted by similarity"
    assert similarities[top_k_indices[1]] >= similarities[top_k_indices[2]], \
        "Results should be sorted by similarity"


def test_cosine_similarity_properties(synthetic_embeddings):
    """Test that cosine similarity has expected properties."""
    # Cosine similarity of a vector with itself should be 1.0
    for i in range(len(synthetic_embeddings)):
        self_sim = np.dot(synthetic_embeddings[i], synthetic_embeddings[i])
        assert np.isclose(self_sim, 1.0, atol=1e-6), \
            f"Self-similarity should be 1.0, got {self_sim}"

    # Cosine similarities should be in range [-1, 1]
    for i in range(len(synthetic_embeddings)):
        for j in range(len(synthetic_embeddings)):
            sim = np.dot(synthetic_embeddings[i], synthetic_embeddings[j])
            assert -1.0 - 1e-10 <= sim <= 1.0 + 1e-10, \
                f"Cosine similarity should be in [-1, 1], got {sim}"


def test_search_with_real_images():
    """Test search with real images to ensure consistency."""
    # Create temporary images
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create test images (solid colors)
        img1 = Image.new('RGB', (224, 224), color=(100, 100, 100))  # Gray
        img2 = Image.new('RGB', (224, 224), color=(105, 105, 105))  # Similar gray
        img3 = Image.new('RGB', (224, 224), color=(255, 0, 0))      # Red (different)

        img1.save(tmpdir / 'img1.png')
        img2.save(tmpdir / 'img2.png')
        img3.save(tmpdir / 'img3.png')

        # Load model and extract embeddings
        model, transform = load_embedding_model()

        embeddings = []
        for img_path in sorted(tmpdir.glob('*.png')):
            img_tensor = load_image(img_path, transform)
            img_batch = img_tensor.unsqueeze(0)
            embedding = extract_embeddings(model, img_batch)
            embeddings.append(embedding[0])

        embeddings = np.array(embeddings)

        # Query with first image (gray)
        query = embeddings[0]
        similarities = np.dot(embeddings, query)

        # Top result should be the query itself
        top_idx = np.argmax(similarities)
        assert top_idx == 0, "Query should be most similar to itself"

        # Second gray should be more similar than red
        assert similarities[1] > similarities[2], \
            "Similar gray should be more similar than different red"


def test_search_k_parameter():
    """Test that k parameter correctly limits results."""
    # Create synthetic embeddings
    np.random.seed(42)
    n_embeddings = 10
    embeddings = np.random.randn(n_embeddings, 512)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    query = embeddings[0]
    similarities = np.dot(embeddings, query)

    # Test different k values
    for k in [1, 3, 5, 10]:
        top_k_indices = np.argsort(similarities)[::-1][:k]
        assert len(top_k_indices) == k, f"Should return exactly {k} results"

        # Results should be sorted in descending order
        for i in range(len(top_k_indices) - 1):
            assert similarities[top_k_indices[i]] >= similarities[top_k_indices[i+1]], \
                "Results should be sorted by similarity (descending)"
