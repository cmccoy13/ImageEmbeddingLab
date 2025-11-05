"""
EmbedLab - Image Embedding and Search Tool
Command-line tool for embedding images, performing nearest-neighbor search,
and detecting near-duplicates and anomalies.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# Default random seed for determinism
DEFAULT_SEED = 42


def set_random_seed(seed):
    """Set random seed for PyTorch and NumPy for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)


# Set default seed
set_random_seed(DEFAULT_SEED)


def load_embedding_model():
    """
    Load pretrained ResNet18 model and remove classification head.

    Returns:
        model: ResNet18 model for extracting embeddings (512-dim)
        transform: Image preprocessing transform
    """
    # Load pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Remove the final classification layer (fc)
    # ResNet18 outputs 512-dimensional embeddings before the fc layer
    model = nn.Sequential(*list(model.children())[:-1])

    # Set to evaluation mode
    model.eval()

    # Define preprocessing transform (ImageNet normalization)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return model, transform


def load_image(image_path, transform):
    """
    Load and preprocess an image.

    Args:
        image_path: Path to the image file
        transform: Preprocessing transform to apply

    Returns:
        Preprocessed image tensor
    """
    try:
        image = Image.open(image_path).convert('RGB')
        return transform(image)
    except Exception as e:
        print(f"Error loading {image_path}: {e}", file=sys.stderr)
        return None


def extract_embeddings(model, image_tensors):
    """
    Extract embeddings from image tensors.

    Args:
        model: The embedding model
        image_tensors: Batch of preprocessed image tensors

    Returns:
        Embeddings as numpy array
    """
    with torch.no_grad():
        embeddings = model(image_tensors)
        # Flatten from (batch, 512, 1, 1) to (batch, 512)
        embeddings = embeddings.squeeze()
        if embeddings.dim() == 1:
            embeddings = embeddings.unsqueeze(0)
        # Normalize embeddings to unit vectors for cosine similarity
        embeddings = embeddings / embeddings.norm(dim=1, keepdim=True)
        return embeddings.cpu().numpy()


def embed(args):
    """
    Compute embeddings for all images and persist to disk.

    Args:
        args: Parsed command-line arguments
    """
    start_time = time.time()

    # Set random seed for reproducibility
    set_random_seed(args.seed)

    # Create output directory
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model and transform
    print("Loading ResNet18 model...")
    model, transform = load_embedding_model()

    # Find all images
    images_dir = Path(args.images_dir)
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    image_paths = sorted([
        p for p in images_dir.iterdir()
        if p.suffix in image_extensions
    ])

    if not image_paths:
        print(f"No images found in {args.images_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(image_paths)} images")
    print(f"Batch size: {args.batch_size}")

    # Process images and extract embeddings
    embeddings_list = []
    valid_paths = []

    print("Extracting embeddings...")
    processing_start = time.time()

    # Process images in batches
    for batch_start in range(0, len(image_paths), args.batch_size):
        batch_end = min(batch_start + args.batch_size, len(image_paths))
        batch_paths = image_paths[batch_start:batch_end]

        # Load and preprocess images in the batch
        batch_tensors = []
        batch_valid_paths = []

        for img_path in batch_paths:
            img_tensor = load_image(img_path, transform)
            if img_tensor is not None:
                batch_tensors.append(img_tensor)
                batch_valid_paths.append(str(img_path))

        # Process batch if we have valid images
        if batch_tensors:
            # Stack tensors into a batch
            img_batch = torch.stack(batch_tensors)

            # Extract embeddings for the entire batch
            batch_embeddings = extract_embeddings(model, img_batch)

            # Add to results
            for embedding in batch_embeddings:
                embeddings_list.append(embedding)
            valid_paths.extend(batch_valid_paths)

        # Progress update
        if batch_end % 10 == 0 or batch_end == len(image_paths):
            elapsed = time.time() - processing_start
            images_per_sec = len(valid_paths) / elapsed if elapsed > 0 else 0
            print(f"Processed {batch_end}/{len(image_paths)} images ({images_per_sec:.2f} images/sec)")

    # Stack embeddings into a single array
    embeddings = np.array(embeddings_list)

    # Save embeddings and metadata
    print("Saving index...")
    np.save(f"{output_dir}/embeddings.npy", embeddings)

    # Save image paths and metadata
    metadata = {
        'paths': valid_paths,
        'embedding_dim': embeddings.shape[1],
        'num_images': len(valid_paths),
        'model': 'ResNet18',
        'seed': args.seed
    }

    with open(output_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    elapsed = time.time() - start_time
    processing_time = time.time() - processing_start
    images_per_sec = len(valid_paths) / processing_time if processing_time > 0 else 0

    # Save metrics
    metrics = {
        'command': 'embed',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'images_processed': len(valid_paths),
        'embedding_dimension': int(embeddings.shape[1]),
        'batch_size': args.batch_size,
        'seed': args.seed,
        'processing_time_sec': round(processing_time, 3),
        'total_time_sec': round(elapsed, 3),
        'images_per_sec': round(images_per_sec, 2),
        'model': 'ResNet18'
    }

    metrics_path = output_dir / 'embed_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Log stats
    print(f"\n{'='*50}")
    print(f"Embedding complete!")
    print(f"Images processed: {len(valid_paths)}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Processing speed: {images_per_sec:.2f} images/sec")
    print(f"Total time: {elapsed:.2f}s (processing: {processing_time:.2f}s)")
    print(f"Index saved to: {output_dir}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"{'='*50}")


def search(args):
    """
    Perform nearest-neighbor search for query images.

    Args:
        args: Parsed command-line arguments
    """
    start_time = time.time()

    # Load index
    index_dir = Path(args.index)

    # Load embeddings and metadata
    embeddings = np.load(f"{index_dir}/embeddings.npy")
    with open(index_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)

    image_paths = metadata['paths']

    # Set random seed for reproducibility (use seed from args or metadata)
    seed = args.seed if hasattr(args, 'seed') and args.seed is not None else metadata.get('seed', DEFAULT_SEED)
    set_random_seed(seed)

    # Load model and transform
    model, transform = load_embedding_model()

    # Find all query images
    query_dir = Path(args.query_dir)
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    query_paths = sorted([
        p for p in query_dir.iterdir()
        if p.suffix in image_extensions
    ])

    if not query_paths:
        print(f"No query images found in {args.query_dir}", file=sys.stderr)
        sys.exit(1)

    # Process each query
    search_start = time.time()
    results = []
    for query_path in query_paths:
        # Extract query embedding
        query_tensor = load_image(query_path, transform)
        if query_tensor is None:
            continue

        query_batch = query_tensor.unsqueeze(0)
        query_embedding = extract_embeddings(model, query_batch)[0]

        # Compute cosine similarities (dot product of normalized vectors)
        similarities = np.dot(embeddings, query_embedding)

        # Get top-k results
        top_k_indices = np.argsort(similarities)[::-1][:args.k]

        # Build result
        query_results = {
            'query': str(query_path),
            'results': [
                {
                    'path': image_paths[idx],
                    'score': float(similarities[idx])
                }
                for idx in top_k_indices
            ]
        }

        results.append(query_results)

    search_time = time.time() - search_start
    elapsed = time.time() - start_time
    avg_time_per_query = search_time / len(results) if len(results) > 0 else 0

    # Save metrics
    metrics = {
        'command': 'search',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'num_queries': len(results),
        'num_indexed_images': len(embeddings),
        'k': args.k,
        'seed': seed,
        'search_time_sec': round(search_time, 3),
        'total_time_sec': round(elapsed, 3),
        'avg_time_per_query_sec': round(avg_time_per_query, 3),
        'queries_per_sec': round(len(results) / search_time, 2) if search_time > 0 else 0
    }

    metrics_path = index_dir / 'search_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSearched {len(query_paths)} queries against {len(embeddings)} indexed images")
    print(f"Search time: {search_time:.3f}s (avg: {avg_time_per_query:.3f}s per query)")
    print(f"Metrics saved to: {metrics_path}")


def analyze(args):
    """
    Detect near-duplicates and anomalies using embeddings.

    Args:
        args: Parsed command-line arguments
    """
    start_time = time.time()

    # Load index
    index_dir = Path(args.index)

    # Load embeddings and metadata
    embeddings = np.load(f"{index_dir}/embeddings.npy")
    with open(index_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)

    image_paths = metadata['paths']
    n_images = len(image_paths)

    # Compute pairwise cosine similarities
    # Since embeddings are normalized, cosine similarity = dot product
    analysis_start = time.time()
    similarity_matrix = np.dot(embeddings, embeddings.T)

    # Find near-duplicates
    duplicate_groups = []
    already_grouped = set()

    for i in range(n_images):
        if i in already_grouped:
            continue

        # Find all images similar to this one (excluding itself)
        similar_indices = np.where(similarity_matrix[i] >= args.dup_threshold)[0]
        similar_indices = [idx for idx in similar_indices if idx != i and idx not in already_grouped]

        if similar_indices:
            # Create a group with this image and all similar images
            group = [image_paths[i]] + [image_paths[idx] for idx in similar_indices]
            duplicate_groups.append(group)

            # Mark all images in this group as already grouped
            already_grouped.add(i)
            already_grouped.update(similar_indices)

    # Find anomalies: images with high mean distance to their k nearest neighbors
    # Use user-specified k or cap at n_images - 1 (can't have more neighbors than other images)
    k_neighbors = min(args.k, n_images - 1)
    anomaly_scores = []

    for i in range(n_images):
        # Get similarities to all other images (excluding self)
        similarities = similarity_matrix[i].copy()
        similarities[i] = -1  # Exclude self

        # Get k nearest neighbors
        top_k_indices = np.argsort(similarities)[::-1][:k_neighbors]
        top_k_similarities = similarities[top_k_indices]

        # Mean distance (1 - similarity) to k nearest neighbors
        mean_distance = 1.0 - np.mean(top_k_similarities)
        anomaly_scores.append((mean_distance, i))

    # Sort by anomaly score (highest first) and get top N
    anomaly_scores.sort(reverse=True)
    top_anomalies = [image_paths[idx] for _, idx in anomaly_scores[:args.anomaly_top]]

    # Build result
    result = {
        'duplicate_groups': duplicate_groups,
        'anomalies': top_anomalies
    }

    analysis_time = time.time() - analysis_start
    elapsed = time.time() - start_time

    # Count total images in duplicate groups
    total_duplicates = sum(len(group) for group in duplicate_groups)

    # Save metrics
    metrics = {
        'command': 'analyze',
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'num_images': n_images,
        'num_duplicate_groups': len(duplicate_groups),
        'total_duplicate_images': total_duplicates,
        'num_anomalies_detected': len(top_anomalies),
        'duplicate_threshold': args.dup_threshold,
        'anomaly_k_neighbors': k_neighbors,
        'anomaly_top': args.anomaly_top,
        'analysis_time_sec': round(analysis_time, 3),
        'total_time_sec': round(elapsed, 3)
    }

    metrics_path = index_dir / 'analyze_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Print result
    print(f"\nAnalysis Results:")
    print(f"Found {len(duplicate_groups)} duplicate groups (threshold: {args.dup_threshold})")
    print(f"Identified {len(top_anomalies)} anomalies (k={k_neighbors} nearest neighbors)")
    print(f"Analysis time: {analysis_time:.3f}s")
    print(f"Metrics saved to: {metrics_path}")


def main():
    """Main entry point for the CLI."""
    parser = argparse.ArgumentParser(
        description='EmbedLab - Image Embedding and Search Tool'
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    subparsers.required = True

    # Embed command
    embed_parser = subparsers.add_parser('embed', help='Embed images into vectors')
    embed_parser.add_argument('--images-dir', required=True, help='Directory containing images')
    embed_parser.add_argument('--out', required=True, help='Output directory for index')
    embed_parser.add_argument('--batch-size', type=int, default=32,
                              help='Batch size for processing images (default: 32)')
    embed_parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                              help=f'Random seed for reproducibility (default: {DEFAULT_SEED})')
    embed_parser.set_defaults(func=embed)

    # Search command
    search_parser = subparsers.add_parser('search', help='Search for similar images')
    search_parser.add_argument('--index', required=True, help='Path to index directory')
    search_parser.add_argument('--query-dir', required=True, help='Directory containing query images')
    search_parser.add_argument('--k', type=int, default=5, help='Number of results to return')
    search_parser.add_argument('--seed', type=int, default=None,
                              help='Random seed for reproducibility (default: use seed from index metadata)')
    search_parser.add_argument('--json', action='store_true', help='Output in JSON format')
    search_parser.set_defaults(func=search)

    # Analyze command
    analyze_parser = subparsers.add_parser('analyze', help='Detect duplicates and anomalies')
    analyze_parser.add_argument('--index', required=True, help='Path to index directory')
    analyze_parser.add_argument('--dup-threshold', type=float, default=0.92,
                                help='Similarity threshold for duplicates')
    analyze_parser.add_argument('--k', type=int, default=5,
                                help='Number of nearest neighbors for anomaly scoring (default: 5)')
    analyze_parser.add_argument('--anomaly-top', type=int, default=8,
                                help='Number of top anomalies to return')
    analyze_parser.add_argument('--json', action='store_true', help='Output in JSON format')
    analyze_parser.set_defaults(func=analyze)

    # Parse arguments and call appropriate function
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
