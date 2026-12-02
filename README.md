# sMLOps

### A lightweight, automated MLOps pipeline for small teams, built entirely on free tools

![Python](https://img.shields.io/static/v1?label=Python&message=3.11&color=blue)
![MLflow](https://img.shields.io/static/v1?label=Tracking%20and%20Registry&message=MLflow&color=0194E2)
![Prefect](https://img.shields.io/static/v1?label=Orchestration&message=Prefect&color=024DFD)
![FastAPI](https://img.shields.io/static/v1?label=Serving&message=FastAPI&color=009688)
![Streamlit](https://img.shields.io/static/v1?label=Dashboard&message=Streamlit&color=FF4B4B)
![Cost](https://img.shields.io/static/v1?label=Infrastructure%20cost&message=zero%20dollars&color=brightgreen)


A machine learning model is not finished when it is trained. Once it is live, the data it sees slowly changes, and its predictions quietly get worse. Most small teams and student projects have no automated way to notice this or to do anything about it.

sMLOps is a working example of how to look after a model once it leaves the notebook. It checks incoming data, notices when that data changes, retrains only when needed, replaces the live model only when a new one is clearly better, and serves the current model through an API. It runs on free and open source tools, on a single laptop.

The demo uses a loan default model, but the model is not the point. The pipeline around it is. Swap in your own model and data, and the same machinery applies.

## What problem does it solve?

* **Bad data goes unnoticed** and quietly damages the model.
* **Retraining is manual**, done on a schedule whether or not it is needed.
* **New models replace old ones without proof** that they are actually better.
* **Nobody knows which model is live** or how it was built.
* **Professional MLOps platforms are expensive** and complex for small teams.

## What does it do?

* **Versions and validates data.** Datasets are tracked with DVC, and every batch is checked before it can be used for training.
* **Watches for drift.** Each new batch of data is compared with the original data, and retraining is triggered only when the data has meaningfully changed.
* **Runs a fair contest.** A newly trained model must beat the current one on a fixed test set before it is allowed to replace it.
* **Keeps a clean model registry.** MLflow records every run and model version, with exactly one version live at a time. Older versions are archived, not deleted.
* **Automates the loop.** The whole process is a Prefect flow that can run on demand or on a weekly schedule.
* **Serves predictions.** A FastAPI service loads the live model, checks every request, and can pick up a newly promoted model without a restart.
* **Explains the model.** SHAP plots show what drives the model's predictions.

## How it works

```mermaid
flowchart TD
    A["Versioned and validated data"] ==> B["Train and track models with MLflow"]
    B ==> C["Model registry: one live model"]
    D["New data arrives"] ==> E{"Has the data drifted?"}
    E ==>|"no"| F["Skip retraining and log the decision"]
    E ==>|"yes"| G["Train a challenger model"]
    G ==> H{"Clearly better than the live model?"}
    H ==>|"yes"| I["Promote it and archive the old one"]
    H ==>|"no"| J["Keep the live model"]
    I ==> C
    C ==> K["API serves the live model"]
```

## Tech stack

* **Data versioning:** DVC
* **Validation:** Pandera
* **Experiment tracking and registry:** MLflow
* **Orchestration:** Prefect
* **Tuning:** Optuna
* **Model:** LightGBM
* **Serving:** FastAPI
* **Explainability:** SHAP

## Project layout

```
sMLOps/
├── data/          Dataset and simulated data batches
├── models/        Current model and its settings
├── reports/       SHAP explanation plots
└── src/           All pipeline and API code
```

The main files inside `src` are `retrain_pipeline.py` (the full automated loop), `api.py` (the prediction service) and `explain.py` (the explanation plots).

## Getting started

1. Clone the repository and move into its folder.

2. Create a Python 3.11 virtual environment named `venv` and activate it:

   ```
   source venv/bin/activate
   ```

3. Install everything listed in `requirements.txt` with pip.

4. Get the data. Download the Home Credit Default Risk dataset from Kaggle and place `application_train.csv` in the `data` folder. If you have access to the project's DVC remote, run `dvc pull` instead.

5. Create the simulated stream of data batches:

   ```
   python src/simulate_batches.py
   ```

6. Run the full pipeline once:

   ```
   python src/retrain_pipeline.py
   ```

7. Open the MLflow interface to see the runs, drift checks and model versions:

   ```
   mlflow ui
   ```

Run every command from the project root folder.

## Running the prediction API

Start the service and open http://127.0.0.1:8000/docs in your browser to try it:

```
PYTHONPATH=src uvicorn api:app
```

The service offers endpoints to check its health, show which model is live, score an applicant, and reload the model after a new one has been promoted.

## Scheduled retraining

To run the pipeline automatically every week, start the Prefect server in one terminal:

```
prefect server start
```

Then, in a second terminal, point Prefect at it and register the weekly schedule by running the pipeline script in its serve mode (see the bottom of `src/retrain_pipeline.py`):

```
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
```

You can then watch and trigger runs from the Prefect interface at http://127.0.0.1:4200.

## Roadmap

* A Streamlit dashboard for scoring applicants and viewing model history
* An automated test suite and continuous integration
* Docker packaging and a hosted demo
* Alerts for retraining and promotion events

## About

sMLOps is a final year project by Om Parab, created to show that production grade MLOps is within reach of individuals and small teams without paid infrastructure. See the LICENSE file for licence terms.