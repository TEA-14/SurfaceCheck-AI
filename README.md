# SurfaceCheck AI

**[Open the live demo](https://surfacecheck-ai.pages.dev/)** · [Interactive API docs](https://surfacecheck-ai.onrender.com/docs) · [Live evaluation metrics](https://surfacecheck-ai.onrender.com/metrics)

Try **Model evaluation → False negative** to see an example where a real crack was missed. Allow time for the free Render instance to wake after inactivity.

**Concrete crack classification with HOG features and logistic regression.** Upload a close-up or explore four examples, including a missed crack and a false alarm. The inspection workspace shows both class probabilities. The evaluation view puts each result in context.

![Inspection workspace showing a concrete patch and class probabilities](docs/inspection.png)

## Results

The selected classifier correctly labeled **582 of 600 held-out patches**. These scores describe one balanced sample of a single dataset. They do not establish performance on independent structures.

| Accuracy | Precision | Recall | F1 | ROC-AUC |
| ---: | ---: | ---: | ---: | ---: |
| 97.00% | 98.29% | 95.67% | 96.96% | 0.9959 |

| Ground truth | Predicted no crack | Predicted crack |
| --- | ---: | ---: |
| No crack | 295 | 5 |
| Crack | 13 | 287 |

Five intact patches triggered false alarms. Thirteen cracks were missed. The four examples below were selected after evaluation using the median crack probability within each outcome. They illustrate behavior and should not be used as a second benchmark.

![True and false predictions for both classes](ml/artifacts/examples.png)

[Metrics JSON](ml/artifacts/metrics.json) · [ROC and confusion matrix](ml/artifacts/evaluation.png) · [Model configuration](ml/artifacts/model_info.json) · [Split audit](ml/artifacts/split.json)

## Architecture

```mermaid
flowchart LR
  A[React + TypeScript] -->|JPEG or PNG| B[FastAPI]
  B --> C[Validate and decode]
  C --> D[Grayscale 96 x 96]
  D --> E[4356 HOG features]
  E --> F[StandardScaler]
  F --> G[Logistic regression]
  G -->|Class probabilities and time| A
  H[Offline training] -->|Versioned pipeline| B
  I[Held-out evaluation] -->|Saved JSON| B
```

- **Frontend** — React, TypeScript, Vite and Tailwind CSS. A sample runs on load. Drag and drop a new photo or select an example to compare the prediction with the dataset label.
- **Backend** — FastAPI and Uvicorn. One trusted Joblib pipeline loads at startup. The API checks the model digest against the evaluation record, bounds upload size and serializes image decoding and inference to limit memory use.
- **ML** — OpenCV, scikit-image and scikit-learn. Training and serving call the same [feature code](ml/src/features.py). The 110 KiB artifact includes preprocessing, scaling and classifier references. The matching Python modules ship alongside it.

## Try it locally

The repository contains the inference artifact and four samples. No dataset download is needed to run the demo. Use only trusted model artifacts. Joblib deserialization can execute code.

### API

From the repository root with Docker installed:

```sh
docker build -t surfacecheck .
docker run --rm -p 8000:10000 surfacecheck
```

Alternatively, use Python 3.12 and uv:

```sh
uv venv --python 3.12
uv pip sync ml/requirements.txt backend/requirements.txt
uv run --no-project --no-sync python -m uvicorn backend.main:app --port 8000
```

### Frontend

In a second terminal with Node.js 26 and npm:

```sh
cd frontend
npm ci
npm run dev
```

Open [the local workspace](http://127.0.0.1:5173/) and [Swagger UI](http://127.0.0.1:8000/docs). Vite proxies /api to port 8000. On Windows, after installing dependencies, run `./start-local.ps1` from the root to use the built preview instead.

## API contract

| Method | Path | Purpose |
| --- | --- | --- |
| GET | /health | Availability and model status. Returns 503 if the model is unavailable. |
| POST | /predict | One multipart field named file. Returns class, both probabilities, model version and inference time. |
| GET | /metrics | Saved held-out metrics, timings and model digest |
| GET | /model-info | Model configuration, classes, training sample count, dataset and limitations |

```sh
curl -F "file=@frontend/public/samples/0.jpg" http://127.0.0.1:8000/predict
```

Use a still JPEG or PNG up to 5 MiB and 16 megapixels. The service processes the upload for this request and does not permanently store it. Inference timing excludes decoding and HTTP overhead. Local median and p95 were 3.021 ms and 3.062 ms over 600 single-image calls. Hosted request time can differ substantially.

## Tests

In the activated Python environment, run `python -m pytest backend/tests ml -q`. The API tests use the four bundled JPEGs. Only the partition audit requires the original dataset and local split manifest.

## Reproduce the experiment

1. Install the Python dependencies above. Download [Mendeley Data v2](https://data.mendeley.com/datasets/5y9wdsg2zt/2). On Windows with WinRAR and Windows tar, save the full ZIP as `data/source.zip` and run `./ml/prepare.ps1`. The script verifies the inner RAR digest before extraction. Alternatively extract the Positive and Negative folders into `data/raw/` and run `python ml/src/explore.py` in the activated environment.
2. Inspect [dataset exploration](ml/notebooks/01_data_exploration.ipynb) and [HOG extraction](ml/notebooks/02_preprocessing_and_hog.ipynb). The six teaching images stay in training.
3. Run the following from the root with the virtual environment active. Use a separate working copy if you want to preserve the published artifacts. The commands overwrite the local pipeline and evaluation files.

```sh
python -m ml.src.prepare
python -m ml.src.train
python -m ml.src.evaluate
python -m pytest backend/tests ml -q
```

### Experiment design

- Sample 2,000 images per class from 40,000 JPEGs with seed 42. Reject identical decoded pixels. Group patches connected by normalized correlation of at least 0.96 on 32 × 32 thumbnails. The screen found 49 multi-image groups and 3,951 groups overall.
- Keep each group together across **2,800 training / 600 validation / 600 test** examples. Each partition is balanced.
- Convert to grayscale and resize to 96 × 96. HOG uses 8 × 8 cells, overlapping 2 × 2 blocks, nine orientation bins and L2-Hys normalization. Each patch yields 4,356 features.
- Fit scaling statistics exclusively on training data. Compare L2 regularization strengths of 10, 100 and 1,000 on validation F1. The selected alpha was 1,000 with 96.51% validation F1. Evaluate the frozen classifier at a 0.5 threshold on the held-out set.

## Limitations

The dataset comes from 458 source photographs. The archive does not provide a verified patch-to-photo mapping. Filename inspection and a 200-file EXIF sample did not establish reliable parent identifiers. Similarity grouping reduces obvious overlap but related patches can still cross partitions. Independent site-level validation is needed.

Shadows, texture and joints can look like cracks. Thin cracks can disappear during resizing. Rectangular inputs are stretched to a square. The output is an uncalibrated estimate for the entire patch. It cannot locate cracks, measure their width or assess structural safety.

## Hosting configuration

The live UI runs on Cloudflare Pages with a FastAPI service on Render. Deployments are manual. Build the root Dockerfile on Render with one free web instance, health path /health and FRONTEND_ORIGINS set to the exact Cloudflare origin. For Cloudflare Pages, build frontend with `npm ci && npm run build` and publish only frontend/dist. Set VITE_API_URL and VITE_GITHUB_URL at build time. The free backend can take time to wake after inactivity.

## Dataset attribution

Çağlar Fırat Özgenel (2019), [Concrete Crack Images for Classification](https://doi.org/10.17632/5y9wdsg2zt.2), Mendeley Data, version 2. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Four original JPEGs appear in frontend/public/samples, ordered as in [examples.json](ml/artifacts/examples.json). The notebook, screenshot and figures resize, arrange or label selected patches. The full dataset is excluded from Git.


