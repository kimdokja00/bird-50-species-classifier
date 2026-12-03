# Bird Species Classifier (50 Species · EfficientNet-B2)

A fine-grained avian image classification system built on **`google/efficientnet-b2`**, fine-tuned across **50 bird species** to achieve **98.80% Top-1** and **100.00% Top-5** accuracy on unseen test images, complete with a zero-dependency local web UI, CLI tool, ONNX export & latency benchmark, and reproducible Google Colab training notebook.

---

## Highlights

- **High Accuracy on 50 Species:** Fine-tuned end-to-end on a curated 50-species subset (`7,826` train / `250` validation / `250` test images), improving **+12.00 percentage points** over a frozen-backbone baseline (`86.80%` → `98.80%` Top-1, `100.00%` Top-5, `0.9879` Macro F1).
- **Offline Web Workstation (`app.py`):** Zero-dependency Python `ThreadingHTTPServer` featuring drag-and-drop upload, file browser, clipboard paste (`Ctrl+V`), Top-K confidence bars, latency readout, and a searchable 50-species index.
- **Command-Line Inference (`classifier.py`):** Fast local image classification (`--top-k`, `--json`, `--list-species`) with automatic EXIF orientation handling and RGB normalization.
- **ONNX Export & Benchmarking:** Includes exported `model.onnx` (opset 14) cutting mean CPU inference time by **34.0%** (`101.48 ms` PyTorch → `66.98 ms` ONNX Runtime) within `4.0 × 10⁻⁶` max logit deviation.
- **Reproducible Training (`bird_species_50_colab.ipynb`):** Self-contained Google Colab T4 notebook that extracts target classes directly from dataset tar archives and outputs weights, CSV reports, and 300-DPI evaluation figures.

---

## Experimental Results

Evaluated on **250 unseen test images** (5 images per species across all 50 classes):

| Configuration | Trainable Scope | Epochs | Training Time (T4 FP16) | Top-1 Accuracy | Top-5 Accuracy | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Frozen Backbone (Baseline) | Classifier head only (`lr=1e-3`) | 3 | 175.00 s | 86.80% | 97.20% | 0.8667 |
| **Full Fine-Tuning** | **All layers (`lr=5e-5`)** | **6** | **459.34 s** | **98.80%** | **100.00%** | **0.9879** |

- **Per-Class Performance:** `47 / 50` classes achieved `100%` test accuracy (`5/5`); the remaining `3` classes had a single misclassification each (`4/5`), with the true label always present in the Top-5 predictions.
- **CPU Inference Benchmark** (40 timed runs after 5 warm-up passes on `1×3×260×260` input):

| Format | Model Size | Mean Latency | p95 Latency | Max Logit Diff |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch SafeTensors (`model.safetensors`) | 29.97 MB | 101.48 ms | 124.10 ms | Reference |
| **ONNX Runtime CPU (`model.onnx`)** | **29.65 MB** | **66.98 ms** | **84.89 ms** | `4.0 × 10⁻⁶` |

<p align="center">
  <img src="ieee_artifacts/model_comparison.png" alt="Frozen Backbone vs Full Fine-Tuning Comparison" width="460" />
  <img src="ieee_artifacts/training_curves.png" alt="Training and Validation Loss and Accuracy Curves" width="600" />
</p>

<details>
<summary><strong>View Confusion Matrix & Per-Species Accuracy Charts</strong></summary>

<p align="center">
  <img src="ieee_artifacts/confusion_matrix.png" alt="50-Species Confusion Matrix" width="560" />
</p>
<p align="center">
  <img src="ieee_artifacts/per_class_accuracy.png" alt="Per-Species Test Accuracy" width="480" />
</p>

</details>

---

## Repository Structure

```text
bird-50-species-classifier/
├── app.py                        # Local HTTP server & REST API (/api/health, /api/species, /api/classify)
├── classifier.py                 # Inference wrapper (BirdClassifier) & CLI entrypoint
├── web/                          # Offline HTML/CSS/JS frontend (drag-and-drop, paste, Top-K bars)
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── bird-species-50-model/        # Fine-tuned 50-class weights & preprocessor config
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── model.safetensors
│   ├── model.onnx
│   └── training_args.bin
├── ieee_artifacts/               # Evaluation metrics (JSON/CSV) & 300-DPI plots
│   ├── dataset_summary.json
│   ├── metrics_summary.json
│   ├── per_class_report.csv
│   ├── top_confused_pairs.csv
│   ├── model_comparison.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── per_class_accuracy.png
├── bird_species_50_colab.ipynb   # Google Colab T4 fine-tuning & evaluation notebook
├── test_classifier.py            # Unit & HTTP endpoint integration tests
├── test_notebook.py              # Colab notebook syntax, species, & ONNX export tests
├── requirements.txt              # Python dependencies
└── .gitignore
```

---

## Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/kimdokja00/bird-50-species-classifier.git
cd bird-50-species-classifier
pip install -r requirements.txt
```

### 2. Launch the Web UI

```bash
python app.py --open
```

This starts the server at `http://127.0.0.1:8000` and opens it in your default browser.

- Upload any bird photo via drag-and-drop, file picker, or `Ctrl+V` clipboard paste.
- Optional server flags: `--host 127.0.0.1`, `--port 8000`, `--model-dir <path>`.

### 3. Run Inference from the CLI

```bash
# Classify an image (Top-5 predictions)
python classifier.py path/to/bird.jpg --top-k 5

# Output structured JSON
python classifier.py path/to/bird.jpg --json

# List all 50 supported bird species
python classifier.py --list-species
```

### 4. Run Automated Tests

```bash
python -m unittest -v test_classifier.py test_notebook.py
```

---

## API Reference (`app.py`)

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the offline classification web interface |
| `/api/health` | `GET` | Returns model readiness, class count (`50`), and compute device (`cpu` / `cuda`) |
| `/api/species?q=...` | `GET` | Lists and filters the 50 supported species |
| `/api/classify?top_k=5` | `POST` | Classifies an uploaded image (`multipart/form-data` or raw image bytes, max 20 MiB) |

---

## Supported Bird Species (50 Classes)

<details>
<summary><strong>Click to view all 50 supported bird species</strong></summary>

1. African Crowned Crane · 2. Albatross · 3. American Avocet · 4. American Flamingo · 5. American Goldfinch · 6. American Kestrel · 7. American Robin · 8. Bald Eagle · 9. Baltimore Oriole · 10. Barn Owl · 11. Barn Swallow · 12. Belted Kingfisher · 13. Bird Of Paradise · 14. Black Swan · 15. Black-capped Chickadee · 16. Blue Heron · 17. California Condor · 18. California Quail · 19. Canary · 20. Cassowary · 21. Cedar Waxwing · 22. Crow · 23. Dalmatian Pelican · 24. Downy Woodpecker · 25. Emperor Penguin · 26. Emu · 27. Eurasian Magpie · 28. Golden Eagle · 29. Great Gray Owl · 30. House Sparrow · 31. Hyacinth Macaw · 32. Indian Roller · 33. Kiwi · 34. Kookaburra · 35. Mallard Duck · 36. Myna · 37. Northern Cardinal · 38. Osprey · 39. Ostrich · 40. Peacock · 41. Peregrine Falcon · 42. Puffin · 43. Quetzal · 44. Red Tailed Hawk · 45. Roadrunner · 46. Ruby Throated Hummingbird · 47. Scarlet Macaw · 48. Shoebill · 49. Snowy Owl · 50. Wood Duck

</details>

---

## Acknowledgements

- **Base Backbone:** [`google/efficientnet-b2`](https://huggingface.co/google/efficientnet-b2) via Hugging Face `transformers`
- **Dataset:** [`chriamue/bird-species-dataset`](https://huggingface.co/datasets/chriamue/bird-species-dataset) (derived from Kaggle's [`gpiosenka/100-bird-species`](https://www.kaggle.com/datasets/gpiosenka/100-bird-species))
