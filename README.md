# Support Ticket Classification & Priority Prediction

Reads an English, German or Turkish support ticket and predicts its category and priority. One fine-tuned multilingual BERT handles four tasks (type, queue, category, priority) in a single forward pass, served through FastAPI with a React dashboard that shows which words drove the decision.

![Dashboard: a login ticket routed to Technical Issue with High priority and the SHAP words behind it](dashboard.jpg)

## Results

Macro-F1 on the held-out test set (4,915 tickets; 22,927 for training, 4,912 for validation):

| Task | Classes | TF-IDF + LinearSVC | mBERT multi-task |
|---|---:|---:|---:|
| Type | 4 | 0.854 | **0.891** |
| Queue | 10 | 0.617 | **0.713** |
| Category | 5 | 0.665 | **0.758** |
| Priority | 4 | 0.649 | **0.746** |
| Average | | 0.696 | **0.777** |

The baseline column takes the better of the plain and class-balanced LinearSVC for each task. The checkpoint was selected on validation, where it averages the same 0.777.

[A second experiment](notebooks/06_xlmr_lora_coral.ipynb) trained XLM-RoBERTa with LoRA (0.95% of parameters trainable), a CORAL ordinal head for priority, and a queue head that also sees the category prediction. It averaged 0.626 on validation, with priority reduced to three classes, so the fully fine-tuned mBERT stayed as the served model.

One prediction without an explanation takes 107 ms at the median and 150 ms at p95 on a laptop CPU (i7-12700H), measured on the model alone without HTTP. SHAP and LIME add roughly 10–20 seconds, so the dashboard shows the prediction first and requests the explanation separately.

## Known Limitations

- **Performance differs by language.** Category macro-F1 on the test set is 0.946 for Turkish, 0.770 for English and 0.613 for German.
- **`critical` exists only in the Turkish data.** The model never predicted it for an English or German test ticket. In Turkish it finds 425 of 450 critical tickets, but also marks 37 of the 174 non-critical ones as critical.
- **Some test tickets resemble training tickets.** About 11% of English and 4% of German test tickets share their first 80 characters with a training ticket, so scores on new data may be lower.
- **The trained checkpoint is not in the repository** (711 MB). Inference needs a compatible file; see [Getting Started](#getting-started).
- **This is a project, not a running service.** The API has no authentication and allows every CORS origin.

## Key Features

- English, German, and Turkish ticket preparation and modeling experiments.
- A shared multilingual BERT backbone with `type`, `queue`, `category`, and `priority` heads.
- Two FastAPI implementations exposing category, priority, and confidence.
- SHAP/LIME word-importance explanations in the layered API; the legacy API's explanation field is currently empty.
- React batch analysis/history and a separate Streamlit demo.
- Prometheus instrumentation in the layered API, Grafana dashboards, and drift-analysis code.
- Docker Compose and Kubernetes examples, with CI lint, API tests, frontend checks, and container-build verification.

## Tech Stack

| Layer | Technology |
|---|---|
| Modeling | Python, PyTorch, Hugging Face Transformers, safetensors, scikit-learn |
| Explainability | SHAP, LIME |
| APIs | FastAPI, Pydantic, Uvicorn |
| Interfaces | React 19, TypeScript, Vite 8, Tailwind CSS, Streamlit |
| Experiments | Jupyter, MLflow, pandas, SciPy |
| Operations | Docker Compose, Kubernetes manifests, Prometheus, Grafana, Loki/Promtail |
| Quality | pytest, Black, flake8, Oxlint, TypeScript |

Python requirements include tested application pins alongside unpinned ML libraries; they are not a complete reproducibility lock. NumPy is pinned to the compatible 1.x ABI used by the pinned pandas/SciPy versions. The frontend uses an npm lockfile.

## Architecture & Project Structure

```text
.
├── data/                 # Raw/processed tickets and schema validation script
├── notebooks/            # EDA, baselines, neural models, BERT/XLM-R experiments
├── src/
│   ├── api/              # Legacy API
│   ├── api_onion/
│   │   ├── core/         # Domain entities, model port, classification use case
│   │   ├── infrastructure/  # BERT adapter, DI, metrics
│   │   └── presentation/    # Layered API and routers (used by the container)
│   └── monitoring/       # Distribution-drift utility
├── frontend/             # React dashboard
├── app.py                # Streamlit demo
├── tests/                # API, decoding, service-control, and load-test code
├── docker/               # API image and monitoring configuration
├── k8s/                  # Example deployment, service, HPA, and configuration
└── docker-compose.yml
```

The APIs load their models independently. Their paths and response fields differ:

| Service | Prediction route | Explanation behavior |
|---|---|---|
| Legacy | `POST /predict` | Optional `explanation` is not populated |
| Layered | `POST /api/v1/tickets/predict` | `explainability` contains SHAP/LIME output when the request sets `"explain": true` |

The model uses `bert-base-multilingual-cased`. Both implementations currently expect `models/bert_multitask_checkpoints/checkpoint-20048/model.safetensors` relative to the repository. Label order and architecture must match the checkpoint; an arbitrary safetensors file or XLM-R checkpoint is not compatible, and loading fails if any weight is missing or unexpected. The `type` and `queue` predictions are computed but not exposed by these API response models.

## Getting Started

Use Python 3.10 (the container/CI target) and Node.js 22 for the dashboard. Python 3.11 can be used for isolated lightweight tests but is not the container target.

```bash
git clone https://github.com/MustafArikan/Support-Ticket-Classification-and-Priority-Prediction.git
cd Support-Ticket-Classification-and-Priority-Prediction
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Supply a compatible checkpoint at the path above. [The BERT notebook](notebooks/04_bert_finetuning.ipynb) contains the training experiment; review its data paths, label mapping, and export format before attempting to reproduce an artifact. Initial tokenizer/backbone downloads also require network access or a populated Hugging Face cache.

For the React interface, run the layered service bound to localhost:

```bash
uvicorn src.api_onion.presentation.main:app --host 127.0.0.1 --port 8001 --reload
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

For the legacy API and Streamlit demo instead:

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
# Run separately:
streamlit run app.py
```

## Configuration

| Setting | Behavior |
|---|---|
| `VITE_API_URL` | Frontend build/dev variable; defaults to `http://localhost:8001` |
| `HF_HOME` | Hugging Face cache location; Compose uses `/app/.cache` |
| `ENABLE_LOCAL_SERVICE_CONTROL` | Defaults to disabled; `true` enables the layered API's local service-start convenience |
| `MLFLOW_TRACKING_URI` | Compose supplies the tracking-server URL; experiment code must use it explicitly |

`ENABLE_LOCAL_SERVICE_CONTROL=true` is only for a trusted local development instance. It allows callers to request a whitelisted Docker Compose service or the Minikube dashboard. Do not enable it on a public API. It is disabled in the default deployment configuration.

The checkpoint path is currently hardcoded; the example Kubernetes ConfigMap's `MODEL_VERSION` and `ENVIRONMENT` keys do not select a model in the application. Do not put credentials or real customer ticket text in committed example configuration.

## Usage

Legacy API:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"My internet connection is not working."}'
```

Layered API:

```bash
curl http://localhost:8001/health
curl -X POST http://localhost:8001/api/v1/tickets/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"My internet connection is not working."}'
```

The legacy service returns 503 for health/prediction when the model is unavailable. The layered health route currently returns 200 with `model_loaded: false` when loading failed; inspect that field rather than treating its status code as readiness. Both prediction services reject unavailable models. Layered metrics are exposed at `/metrics`.

## Testing

```bash
python -m pytest tests/
```

Tests cover legacy API validation/errors, checkpoint-free decoding, the local service-control gate/process invocation, and Streamlit initialization with an offline API. They use fake model boundaries and do not measure checkpoint accuracy or SHAP/LIME quality. The decoding test requires PyTorch even without a checkpoint.

Load testing requires a separately running, checkpoint-backed service:

```bash
locust -f tests/locustfile.py --host http://localhost:8000
```

## Development & Quality

```bash
python -m pip install black==26.5.1 flake8==7.3.0
black --check src/ tests/
flake8 src/ tests/ --count --max-complexity=10 --max-line-length=127 --statistics
python -m pip check
cd frontend
npm run lint
npm run build
```

GitHub Actions runs on pushes and pull requests to `main` with read-only repository permissions. Python checks, frontend checks, and the container build are separate jobs. The container builder resolves and builds the complete wheel dependency set; the runtime installs it offline and runs `pip check`. A proposed build change is not verified until the corresponding CI run completes successfully. CI does not publish an image or deploy a cluster.

## Deployment

```bash
docker compose up --build
```

Compose serves the **layered** API on port 8001 with `./models` mounted read-only, and the React dashboard on port 8085, which calls it. To run only these two with their dependencies: `docker compose up --build frontend`.

Other Compose ports include MLflow 5000, Prometheus 9090, Grafana 3000, and Loki 3100. Monitoring images use moving tags and several services assume Linux host mounts. Bind/restrict operational ports and configure credentials before any nonlocal use.

Kubernetes runs locally on kind: `bash k8s/kind-up.sh` (needs `kind`, `kubectl` and the `staj-api` image from `docker compose build api`). It mounts `./models` into the node, serves the API at `localhost:8090`, installs metrics-server for the HPA, and opens the Kubernetes Dashboard through `kubectl proxy` on port 8002. Pods request 1.5 GiB and are limited to 2 GiB of memory, which fits the BERT checkpoint; the first start downloads the base model from Hugging Face.

## Roadmap

- Consolidate the APIs or provide separately tested deployment profiles.
- Make checkpoint selection configurable.
- Add real-model readiness, explanation, latency, and held-out quality checks.
- Align Compose/Kubernetes, model storage, metrics, frontend routing, and resource sizing.
- Add dependency constraints/locks, authentication, restricted CORS, and operational hardening.

## Contributing

Include a reproduction and regression test for behavior changes. Keep checkpoint-free tests independent of model downloads, report frontend/Python checks separately, and identify any real-model checks you could not run. Do not commit checkpoints, credentials, or sensitive ticket data.

## License

Code is distributed under the [MIT License](LICENSE). Verify source-dataset and pretrained-model terms separately.

## Author

[Mustafa Arıkan](https://github.com/MustafArikan)
