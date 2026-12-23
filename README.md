# Census Income Classification — Machine Learning Pipeline with FastAPI

An end-to-end machine learning project that trains, evaluates,
and serves a Random Forest classifier for predicting whether
an individual's annual income exceeds $50,000 using census data.

Developed by Colby Fisher as part of the Udacity Machine Learning
DevOps Engineer Nanodegree curriculum.

## Repository

https://github.com/colby-fisher/Deploying-a-Scalable-ML-Pipeline-with-FastAPI

## Project Highlights

- Reproducible machine learning training pipeline
- Random Forest binary classification
- Training and test data separation with stratified sampling
- Consistent preprocessing using saved encoders
- Evaluation across 101 categorical data slices
- REST API built with FastAPI and Pydantic
- 12 automated machine learning and API tests
- Automated continuous integration using GitHub Actions
- Model documentation and ethical considerations

## Technologies

Python 3.10, pandas, NumPy, scikit-learn, FastAPI, Pydantic,
Uvicorn, pytest, Flake8, Git, and GitHub Actions.

## Dataset

The project uses the Adult Census Income dataset from the
UCI Machine Learning Repository.

Dataset source:
https://archive.ics.uci.edu/dataset/2/adult

- Original observations: 32,561
- Observations after duplicate removal: 32,537
- Input features: 14
- Encoded model features: 108
- Training observations: 26,029
- Test observations: 6,508
- Training/test split: 80/20
- Random seed: 42

Unknown categorical values are retained as a separate category.
Preprocessing encoders are fitted exclusively on training data
and reused during evaluation and inference.

## Model Performance

The Random Forest classifier achieved the following results
on the held-out test dataset:

| Metric | Result |
| --- | ---: |
| Accuracy | 87.12% |
| Precision | 80.02% |
| Recall | 62.05% |
| F1-score | 69.90% |
| ROC-AUC | 92.16% |
| Majority-class baseline accuracy | 75.91% |

Performance was also evaluated across 101 observed categorical
slices. Detailed results are available in
[slice_output.txt](slice_output.txt).

See [model_card.md](model_card.md) for model documentation,
evaluation methodology, limitations, and ethical considerations.

## Repository Structure

```text
.
├── .github/workflows/manual.yml
├── data/
│   └── census.csv
├── ml/
│   ├── __init__.py
│   ├── data.py
│   └── model.py
├── model/
│   ├── model.pkl
│   ├── encoder.pkl
│   └── lb.pkl
├── screenshots/
│   ├── continuous_integration.png
│   ├── local_api.png
│   └── unit_test.png
├── environment.yml
├── requirements.txt
├── train_model.py
├── main.py
├── local_api.py
├── test_ml.py
├── test_api.py
├── model_card.md
├── slice_output.txt
└── README.md
```

## Environment Setup

Clone the repository:

```bash
git clone https://github.com/colby-fisher/Deploying-a-Scalable-ML-Pipeline-with-FastAPI.git
cd Deploying-a-Scalable-ML-Pipeline-with-FastAPI
```

Using Python 3.10 and pip:

```bash
python -m venv fastapi
source fastapi/bin/activate
python -m pip install -r requirements.txt
```

Alternatively, use Conda:

```bash
conda env create -f environment.yml
conda activate fastapi
```

## Train the Model

```bash
python train_model.py
```

The training pipeline removes duplicate observations,
creates a stratified training/test split, preprocesses the data,
trains the classifier, saves model artifacts, and evaluates
overall and categorical slice performance.

## Run the API

```bash
python -m uvicorn main:app --reload
```

The API is available locally at:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | / | Returns a welcome message |
| POST | /data/ | Returns a predicted income category |

### Example POST Request

```json
{
  "age": 37,
  "workclass": "Private",
  "fnlgt": 178356,
  "education": "HS-grad",
  "education-num": 10,
  "marital-status": "Married-civ-spouse",
  "occupation": "Prof-specialty",
  "relationship": "Husband",
  "race": "White",
  "sex": "Male",
  "capital-gain": 0,
  "capital-loss": 0,
  "hours-per-week": 40,
  "native-country": "United-States"
}
```

Example response:

```json
{
  "result": "<=50K"
}
```

With the server running, execute the local HTTP client in
a separate terminal:

```bash
python local_api.py
```

Both GET and POST requests were verified with HTTP status 200.

## Automated Testing

Run all 12 automated tests:

```bash
python -m pytest -v
```

The test suite includes eight machine learning tests and four
API tests covering preprocessing, training, inference, metrics,
serialization, categorical slices, endpoint functionality,
and input validation.

Run linting:

```bash
python -m flake8 . --max-line-length=127 --show-source --statistics
```

## Continuous Integration

GitHub Actions automatically installs dependencies, runs
Flake8, and executes pytest on pushes and pull requests
targeting the main branch.

Both linting and automated testing must pass for the
workflow to succeed.

[View GitHub Actions](https://github.com/colby-fisher/Deploying-a-Scalable-ML-Pipeline-with-FastAPI/actions)

## Verification Screenshots

- [Passing machine learning unit tests](screenshots/unit_test.png)
- [Successful local API requests](screenshots/local_api.png)
- [Successful continuous integration](screenshots/continuous_integration.png)

## Limitations and Responsible Use

This project is intended for educational purposes.
The dataset contains historical demographic and socioeconomic
information, including sensitive attributes.

Performance varies across demographic groups, and some
categorical slices contain relatively few observations.
The model should not be used for employment, lending,
eligibility, or other consequential individual decisions.

Serialized model artifacts should only be loaded from
trusted sources.

## Acknowledgments

- Udacity for the project starter code and curriculum.
- UCI Machine Learning Repository for the Adult dataset.

## Author

Colby Fisher

[GitHub](https://github.com/colby-fisher) |
[LinkedIn](https://www.linkedin.com/in/colby-fisher-23178337b/)
