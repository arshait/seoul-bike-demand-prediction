# Seoul Bike Demand Prediction

Machine Learning Zoomcamp 2026, Capstone 1. This project predicts how many public bikes will be rented in Seoul during a given hour, using the calendar and the weather, and serves the model through a FastAPI web service in Docker and Kubernetes.

## Problem description

Seoul runs a large public bike-sharing system. Demand changes a lot from hour to hour: commuting peaks on workdays, quiet nights, warm summer afternoons, and sudden drops when it rains. The operator has to plan ahead for these swings. If too few bikes are available, riders wait or give up. If maintenance or rebalancing work is scheduled during a busy hour, it removes bikes exactly when they are needed.

This project builds a regression model that estimates the **number of bikes rented city-wide in one hour**.

**How the solution is used.** An operations planner takes the next day's hourly weather forecast and sends each hour to the prediction API. For every hour the API returns the expected number of rentals and a demand level (`low`, `medium`, or `high`). The planner uses that hourly profile to:

- schedule bike rebalancing crews before the morning and evening peaks,
- place maintenance and cleaning in low-demand hours,
- reduce staffing on rainy or cold days when fewer riders are expected.

## Dataset

[Seoul Bike Sharing Demand](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) from the UCI Machine Learning Repository (DOI [10.24432/C5F62R](https://doi.org/10.24432/C5F62R)), licensed under CC BY 4.0.

The original file is included unchanged at `data/seoul_bike_sharing.csv`. It can also be downloaded from `https://archive.ics.uci.edu/static/public/560/data.csv` (SHA-256 `e392e3be042e7c0e58b48329a777206acb7f3400da95ee7cf405da5eb99d283e`).

It contains 8,760 hourly records from 1 December 2017 to 30 November 2018.

| Feature | Description |
| --- | --- |
| `Rented Bike Count` | **Target**: bikes rented in that hour |
| `Date`, `Hour` | Day and hour (0-23) |
| `Temperature`, `Dew point temperature` | °C |
| `Humidity` | % |
| `Wind speed` | m/s |
| `Visibility` | units of 10 m, capped at 2000 |
| `Solar Radiation` | MJ/m² |
| `Rainfall` (mm), `Snowfall` (cm) | Precipitation |
| `Seasons` | Winter, Spring, Summer, Autumn |
| `Holiday` | Holiday or No Holiday |
| `Functioning Day` | Whether the system was operating |

## Data preparation and EDA

The full analysis is in [`notebook.ipynb`](notebook.ipynb).

- No missing values or duplicate rows.
- 295 hours when the system was closed all have zero rentals. They are removed from training, leaving 8,465 hours.
- 17 hours report 0% humidity, which is physically impossible given the dew point. They are treated as missing and imputed with the training median.
- Added features: day of week, a day-off flag (weekend or holiday), rain and snow flags, and a combined hour and day-type category.

Key findings:

- Workdays have commuting peaks at 8:00 and 18:00, while weekends and holidays have one broad afternoon peak.
- Demand rises with temperature up to about 30 °C. Rainy hours average about 167 rentals compared with about 766 in dry hours.
- Temperature and hour of day are the most important features in both mutual information and permutation importance.

![Hourly pattern](reports/figures/hourly_pattern.png)

![Weather effects](reports/figures/weather_effects.png)

![Permutation importance](reports/figures/permutation_importance.png)

## Model training and selection

Whole calendar weeks are assigned to training (4,625 hours), validation (1,968), and test (1,872), with every season present in each part. Keeping weeks together stops neighbouring hours from leaking across splits.

Each model is a scikit-learn `Pipeline` that imputes missing values, scales numeric inputs for the linear model, and one-hot encodes categories. Hyperparameters were tuned with `GridSearchCV` using 5-fold `GroupKFold` over training weeks. RMSE is the main metric because large misses at peak hours matter most for planning.

| Model | Parameters tuned | Best parameters | CV RMSE | Validation RMSE | Validation R² |
| --- | --- | --- | ---: | ---: | ---: |
| Hourly average baseline | none | none | n/a | 553.3 | 0.282 |
| Ridge regression | `alpha` | 1.0 | 340.4 | 346.5 | 0.719 |
| Decision tree | `max_depth`, `min_samples_leaf` | 10, 5 | 254.5 | 250.3 | 0.853 |
| Random forest | `max_depth`, `min_samples_leaf`, `max_features` | None, 1, 0.5 | 197.3 | 187.9 | 0.917 |
| XGBoost | `learning_rate`, `max_depth` | 0.06, 4 | 191.5 | 186.7 | 0.918 |
| **Histogram gradient boosting** | `learning_rate`, `max_leaf_nodes` | **0.06, 15** | 195.4 | **182.8** | **0.922** |

Histogram gradient boosting was selected for its lowest validation RMSE. All tuning results are in `reports/tuning_results.csv`.

| Split | RMSE | MAE | R² |
| --- | ---: | ---: | ---: |
| Train | 107.8 | 68.1 | 0.972 |
| Validation | 182.8 | 119.0 | 0.922 |
| **Test** | **204.7** | **128.5** | **0.888** |

![Test errors](reports/figures/test_errors.png)

## Repository structure

```text
data/seoul_bike_sharing.csv   Original UCI dataset
notebook.ipynb                EDA, feature importance, model comparison and tuning
bike_demand.py                Shared data cleaning, features, split, and model definitions
train.py                      Trains the selected model and saves it
predict.py                    FastAPI prediction service
test_client.py                Sends an example request to a running service
models/bike_demand.joblib     Trained preprocessing and model pipeline
reports/                      Metrics, tuning results, charts, deployment evidence
tests/                        Automated tests
k8s/                          Kubernetes deployment and service manifests
requirements.txt              All dependencies for training, notebook, and tests
requirements-api.txt          Runtime dependencies used by the Docker image
Dockerfile                    Container for the API
```

## Setup

Python 3.11 is required. Check your version with `python --version`, then clone the repository and create a virtual environment.

**Windows (PowerShell)**

```powershell
git clone https://github.com/arshait/seoul-bike-demand-prediction.git
cd seoul-bike-demand-prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux / macOS**

```bash
git clone https://github.com/arshait/seoul-bike-demand-prediction.git
cd seoul-bike-demand-prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If Python 3.11 is not installed, [uv](https://docs.astral.sh/uv/) can provide it. Replace the `venv` and `pip` steps above with:

```bash
uv venv .venv --python 3.11
uv pip install --python .venv -r requirements.txt
```

Then activate the environment with `.\.venv\Scripts\Activate.ps1` (Windows) or `source .venv/bin/activate` (Linux/macOS).

## Reproduce the notebook and training

With the virtual environment active:

```bash
python -m nbconvert --to notebook --execute notebook.ipynb --inplace --ExecutePreprocessor.timeout=1200
python train.py
```

The notebook takes a couple of minutes because it reruns all hyperparameter searches. `train.py` retrains the selected model, writes `models/bike_demand.joblib` and `reports/metrics.json`, and checks that the saved model gives identical predictions. A trained model is already included, so you can skip straight to the API.

## Run the API locally

```bash
python -m uvicorn predict:app --host 0.0.0.0 --port 9696
```

Open <http://localhost:9696/docs> for the interactive API page, or run this in a second terminal:

```bash
python test_client.py
```

### Endpoints

- `GET /health` confirms the service and model are loaded.
- `POST /predict` predicts rentals for one hour.

Example request body:

```json
{
  "date": "2018-06-13",
  "hour": 18,
  "is_holiday": false,
  "functioning_day": true,
  "temperature_c": 26.0,
  "humidity_pct": 50,
  "wind_speed_ms": 2.0,
  "visibility_10m": 2000,
  "dew_point_c": 14.8,
  "solar_radiation_mj_m2": 1.2,
  "rainfall_mm": 0.0,
  "snowfall_cm": 0.0
}
```

Response:

```json
{
  "predicted_rentals": 3013.6,
  "demand_level": "high"
}
```

`demand_level` is `low` below 268 rentals, `high` from 864 rentals, and `medium` in between. These cut-offs are the thirds of the training data. If `functioning_day` is `false`, the API returns 0 rentals and `closed`. Invalid inputs return HTTP 422.

## Run with Docker

```bash
docker build -t bike-demand-api:capstone .
docker run --rm -p 9696:9696 bike-demand-api:capstone
```

In a second terminal:

```bash
python test_client.py http://127.0.0.1:9696
```

The image uses `python:3.11-slim`, installs `requirements-api.txt`, includes the trained model, and runs as a non-root user.

## Deploy to Kubernetes

The service was deployed to a local Kubernetes cluster with [kind](https://kind.sigs.k8s.io/). You need Docker, `kind`, and `kubectl`.

```bash
docker build -t bike-demand-api:capstone .
kind create cluster --name bike-demand
kind load docker-image bike-demand-api:capstone --name bike-demand
kubectl --context kind-bike-demand apply -f k8s/
kubectl --context kind-bike-demand rollout status deployment/bike-demand
kubectl --context kind-bike-demand get pods,svc
kubectl --context kind-bike-demand port-forward service/bike-demand 9696:80
```

While port forwarding is running, test the deployed service from another terminal:

```bash
python test_client.py http://127.0.0.1:9696
```

The image below shows the recorded cluster output and a screenshot of a successful prediction made through the deployed service. The raw output is in `reports/kubernetes_test.txt`.

![Kubernetes deployment test](reports/kubernetes_deployment.png)

Remove the cluster when finished:

```bash
kind delete cluster --name bike-demand
```

## Tests

```bash
python -m pytest -q
```

The 9 tests cover the dataset checksum, cleaning, split separation, the saved model's metrics, and the API's health, prediction, and validation behaviour.

## Limitations

- The data covers one year, so later growth of the bike fleet or price changes are not captured.
- The model was trained on observed weather. Using weather forecasts in production will add some error.
- Predictions are city-wide totals and do not describe individual stations.
- Errors are largest during the 8:00 and 18:00 peaks and in spring.

## Acknowledgements

- Sathishkumar V E, Jangwoo Park, and Yongyun Cho for the Seoul Bike Sharing Demand dataset.
- Alexey Grigorev and DataTalks.Club for Machine Learning Zoomcamp.
