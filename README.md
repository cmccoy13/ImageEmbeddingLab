# EmbedLab - Image Embedding and Search Tool

A command-line tool for embedding images into fixed-length vectors, performing nearest-neighbor search, and detecting near-duplicates and anomalies.

## Features

- **Embed**: Generate embeddings for images using a pretrained vision model
- **Search**: Find similar images using cosine similarity
- **Analyze**: Detect near-duplicate images and anomalies

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Embed Images

Compute embeddings for all images and save them to disk:

```bash
python embedlab.py embed --images-dir ./assets/images --out ./index
```

### 2. Search for Similar Images

Find the top-k most similar images for each query:

```bash
python embedlab.py search --index ./index --query-dir ./assets/queries --k 5 --json
```

### 3. Analyze for Duplicates and Anomalies

Detect near-duplicates and find anomalous images:

```bash
python embedlab.py analyze --index ./index --dup-threshold 0.92 --anomaly-top 8 --json
```

## Technical Details

### Backbone Model
- **Model**: ResNet18 (pretrained on ImageNet)
- **Framework**: PyTorch/torchvision
- **Embedding Dimension**: 512

### Similarity Metric
- Cosine similarity (normalized dot product)

### Key Assumptions
- Images are in common formats (PNG, JPG, JPEG)
- Images are resized to 224x224 for model input
- Normalization uses ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- Results are deterministic with fixed random seed

## Testing

Run the unit tests:

```bash
pytest tests/
# or with verbose output
pytest -v tests/
```

## Project Structure

```
UltraAI/
├── embedlab.py          # Main CLI tool
├── tests/               # Unit tests
│   ├── __init__.py
│   ├── test_embed.py
│   ├── test_search.py
│   └── test_analyze.py
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── assets/             # Input data
    ├── images/
    ├── queries/
    └── weights/
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- See requirements.txt for full list


## Optional Enhancements

-Help messages. --help commands can be used to specify which functions are available, and how to call each one.
 This was my first enhancement since it makes usage easier and more clear for the user.

-Seed specification. Can use the --seed command line argument to specify a seed value. I've added this enhancement
 since this should allow for easier testing of the project/future work.

-Batching. Can use the --batch-size argument to specify a batch size to use when creating embeddings. This should
 improve speed/performance, especially when using extremely large image sets. When testing this, I created and used
 a small set of 10 images. When adding batching, going from a batch size of 1 to 5 improved performance by about 40%.

-Scaling anomaly scoring. Can now specify --k and --anomaly-top flags to customize this command a bit more. I added this
 because it should allow for more useful anomaly results, plus the other two commands had upgrades already, so I figured 
 this one needed some love too.

-Metrics files. When you run any of the three commands, a file is created in /index. Command line tools are great, but if
 you actually want to track what's going on, output files are very important. If you ever want to compare runs using
 different parameters, comparing these files will be important. One thing to note is that I am only storing the latest run
 of each command type in a file, but a future improvement could be appending a date or some identifier to these files in
 order to keep the metrics from all runs.




