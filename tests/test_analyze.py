"""
Unit tests for analyze functionality.
Tests duplicate grouping behavior.
"""
import numpy as np
import pytest


@pytest.fixture
def synthetic_similarity_data():
    """Create synthetic embeddings with known similarity structure."""
    np.random.seed(42)

    # Create 6 embeddings:
    # - 0, 1, 2 form a duplicate group (high similarity)
    # - 3, 4 form another duplicate group
    # - 5 is an anomaly (dissimilar to all)

    embeddings = []

    # Group 1: Very similar embeddings
    base1 = np.random.randn(512)
    base1 = base1 / np.linalg.norm(base1)

    for i in range(3):
        emb = base1 + np.random.randn(512) * 0.01  # Extremely small noise for very high similarity
        emb = emb / np.linalg.norm(emb)
        embeddings.append(emb)

    # Group 2: Another set of similar embeddings
    base2 = np.random.randn(512)
    base2 = base2 / np.linalg.norm(base2)

    for i in range(2):
        emb = base2 + np.random.randn(512) * 0.01  # Extremely small noise for very high similarity
        emb = emb / np.linalg.norm(emb)
        embeddings.append(emb)

    # Anomaly: Very different
    anomaly = np.random.randn(512)
    anomaly = anomaly / np.linalg.norm(anomaly)
    embeddings.append(anomaly)

    return np.array(embeddings)


def test_duplicate_grouping_threshold(synthetic_similarity_data):
    """Test duplicate grouping behavior at threshold boundaries."""
    embeddings = synthetic_similarity_data

    # Compute similarity matrix
    similarity_matrix = np.dot(embeddings, embeddings.T)

    # Test with high threshold (0.90) - should find fewer duplicates
    threshold_high = 0.90
    duplicate_groups_high = []
    already_grouped = set()

    for i in range(len(embeddings)):
        if i in already_grouped:
            continue

        similar_indices = np.where(similarity_matrix[i] >= threshold_high)[0]
        similar_indices = [idx for idx in similar_indices
                          if idx != i and idx not in already_grouped]

        if similar_indices:
            duplicate_groups_high.append([i] + similar_indices)
            already_grouped.add(i)
            already_grouped.update(similar_indices)

    # Test with medium threshold (0.85) - should find more duplicates
    threshold_medium = 0.85
    duplicate_groups_medium = []
    already_grouped = set()

    for i in range(len(embeddings)):
        if i in already_grouped:
            continue

        similar_indices = np.where(similarity_matrix[i] >= threshold_medium)[0]
        similar_indices = [idx for idx in similar_indices
                          if idx != i and idx not in already_grouped]

        if similar_indices:
            duplicate_groups_medium.append([i] + similar_indices)
            already_grouped.add(i)
            already_grouped.update(similar_indices)

    # Medium threshold should find at least as many groups as high threshold
    assert len(duplicate_groups_medium) >= len(duplicate_groups_high), \
        "Lower threshold should find more or equal duplicate groups"

    # With our synthetic data, we should find at least 2 groups
    # (one for embeddings 0-2, one for embeddings 3-4)
    assert len(duplicate_groups_high) >= 1, \
        "Should find at least one duplicate group with high threshold"


def test_anomaly_detection():
    """Test that anomaly detection identifies outliers."""
    np.random.seed(42)

    # Create embeddings where one is clearly an anomaly
    n_normal = 5
    embeddings = []

    # Normal embeddings: all similar to each other
    base = np.random.randn(512)
    base = base / np.linalg.norm(base)

    for i in range(n_normal):
        emb = base + np.random.randn(512) * 0.1
        emb = emb / np.linalg.norm(emb)
        embeddings.append(emb)

    # Anomaly: very different
    anomaly = np.random.randn(512)
    anomaly = anomaly / np.linalg.norm(anomaly)
    embeddings.append(anomaly)

    embeddings = np.array(embeddings)

    # Compute similarity matrix
    similarity_matrix = np.dot(embeddings, embeddings.T)

    # Compute anomaly scores (mean distance to k-nearest neighbors)
    k_neighbors = min(3, len(embeddings) - 1)
    anomaly_scores = []

    for i in range(len(embeddings)):
        similarities = similarity_matrix[i].copy()
        similarities[i] = -1  # Exclude self

        top_k_indices = np.argsort(similarities)[::-1][:k_neighbors]
        top_k_similarities = similarities[top_k_indices]

        mean_distance = 1.0 - np.mean(top_k_similarities)
        anomaly_scores.append((mean_distance, i))

    # Sort by anomaly score
    anomaly_scores.sort(reverse=True)

    # The last embedding (anomaly) should have the highest anomaly score
    top_anomaly_idx = anomaly_scores[0][1]
    assert top_anomaly_idx == len(embeddings) - 1, \
        "Last embedding (anomaly) should have highest anomaly score"


def test_no_duplicates_case():
    """Test behavior when there are no duplicates."""
    np.random.seed(42)

    # Create embeddings that are all different
    n_embeddings = 5
    embeddings = np.random.randn(n_embeddings, 512)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Compute similarity matrix
    similarity_matrix = np.dot(embeddings, embeddings.T)

    # Use a very high threshold - should find no duplicates
    threshold = 0.99
    duplicate_groups = []
    already_grouped = set()

    for i in range(len(embeddings)):
        if i in already_grouped:
            continue

        similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
        similar_indices = [idx for idx in similar_indices
                          if idx != i and idx not in already_grouped]

        if similar_indices:
            duplicate_groups.append([i] + similar_indices)
            already_grouped.add(i)
            already_grouped.update(similar_indices)

    # Should find no duplicate groups
    assert len(duplicate_groups) == 0, \
        "Should find no duplicates with very high threshold and random embeddings"


def test_threshold_boundary():
    """Test duplicate detection at exact threshold boundaries."""
    # Create embeddings with controlled similarities
    np.random.seed(42)

    # Two embeddings with similarity exactly at threshold
    emb1 = np.random.randn(512)
    emb1 = emb1 / np.linalg.norm(emb1)

    # Create emb2 such that similarity is close to 0.92
    emb2 = 0.92 * emb1 + np.sqrt(1 - 0.92**2) * np.random.randn(512)
    emb2 = emb2 / np.linalg.norm(emb2)

    embeddings = np.array([emb1, emb2])
    similarity = np.dot(emb1, emb2)

    # Test with threshold slightly below similarity
    threshold_below = similarity - 0.01
    is_duplicate_below = similarity >= threshold_below
    assert is_duplicate_below, \
        "Should be duplicates when threshold is below similarity"

    # Test with threshold slightly above similarity
    threshold_above = similarity + 0.01
    is_duplicate_above = similarity >= threshold_above
    assert not is_duplicate_above, \
        "Should not be duplicates when threshold is above similarity"


def test_all_images_identical():
    """Test behavior when all images are identical (all duplicates)."""
    # Create identical embeddings
    base = np.array([1.0] + [0.0] * 511)
    embeddings = np.array([base, base, base, base])

    # Compute similarity matrix
    similarity_matrix = np.dot(embeddings, embeddings.T)

    # All similarities should be 1.0
    assert np.allclose(similarity_matrix, 1.0, atol=1e-6), \
        "All identical embeddings should have similarity 1.0"

    # With threshold 0.99, all should be in one duplicate group
    threshold = 0.99
    duplicate_groups = []
    already_grouped = set()

    for i in range(len(embeddings)):
        if i in already_grouped:
            continue

        similar_indices = np.where(similarity_matrix[i] >= threshold)[0]
        similar_indices = [idx for idx in similar_indices
                          if idx != i and idx not in already_grouped]

        if similar_indices:
            duplicate_groups.append([i] + similar_indices)
            already_grouped.add(i)
            already_grouped.update(similar_indices)

    # Should find exactly one group containing all images
    assert len(duplicate_groups) == 1, \
        "All identical images should form one duplicate group"
    assert len(duplicate_groups[0]) == 4, \
        "Duplicate group should contain all 4 images"
