# Model Card

For additional information about model cards, see:
https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This binary classification model was developed by Colby Fisher
as part of the Udacity Deploying a Machine Learning Pipeline
with FastAPI project.

The model uses a scikit-learn RandomForestClassifier to predict
whether an individual's annual income is above $50,000.

The model was trained using Python 3.10 and scikit-learn 1.5.1
with the following hyperparameters:

- Number of estimators: 100.
- Maximum tree depth: 20.
- Minimum samples per leaf: 2.
- Random state: 42.
- Number of parallel jobs: -1.

Categorical features are transformed using OneHotEncoder,
and target labels are encoded using LabelBinarizer. The
trained model and preprocessing objects are serialized as
pickle files in the model directory.

## Intended Use

The model is intended for educational purposes, demonstrating
a reproducible machine learning classification pipeline,
categorical performance analysis, automated testing, and
model inference through a REST API.

The model predicts one of two income categories: <=50K or >50K.

It is not intended for employment screening, lending,
insurance, eligibility determination, or other consequential
decisions about individuals.

## Training Data

The training data originates from the UCI Adult Census Income
dataset supplied with the project.

Dataset reference:
https://archive.ics.uci.edu/dataset/2/adult

The original dataset contains 32,561 observations, 14 predictor
features, and one target variable named salary.

A total of 24 duplicate records were removed, leaving 32,537
observations. Unknown categorical values represented by a
question mark were retained as separate categories.

The cleaned dataset was divided using a stratified 80/20
train-test split with a random seed of 42.

The training dataset contains 26,029 observations, including
19,758 individuals in the <=50K class and 6,271 individuals
in the >50K class.

Preprocessing produced 108 encoded predictor features.
The categorical encoder and label binarizer were fitted
exclusively on the training dataset to prevent data leakage.

## Evaluation Data

The held-out test dataset contains 6,508 observations,
including 4,940 individuals in the <=50K class and 1,568
individuals in the >50K class.

The test dataset was not used to fit the model or preprocessing
objects.

The model was evaluated using overall classification metrics
and 101 observed categorical slices across all eight
categorical predictor features.

## Metrics

The primary evaluation metrics are precision, recall, and
F1-score for the positive income class (>50K).

Accuracy and ROC-AUC are included as supplementary metrics.

| Metric | Test Set Performance |
| --- | ---: |
| Precision | 0.8002 |
| Recall | 0.6205 |
| F1-score | 0.6990 |
| Accuracy | 0.8712 |
| ROC-AUC | 0.9216 |
| Majority-class baseline accuracy | 0.7591 |

The model improves accuracy over the majority-class baseline
by approximately 11.21 percentage points.

The confusion matrix contains 4,697 true negatives,
243 false positives, 595 false negatives, and
973 true positives.

The model demonstrates relatively high precision but misses
approximately 38 percent of actual positive-class observations.

Selected categorical slice results are shown below using
the original dataset category names.

| Feature | Category | Count | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Sex | Female | 2130 | 0.8229 | 0.5669 | 0.6713 |
| Sex | Male | 4378 | 0.7963 | 0.6309 | 0.7040 |
| Race | White | 5525 | 0.8020 | 0.6277 | 0.7042 |
| Race | Black | 644 | 0.8462 | 0.5057 | 0.6331 |
| Race | Asian-Pac-Islander | 208 | 0.7143 | 0.6364 | 0.6731 |
| Race | Amer-Indian-Eskimo | 66 | 0.7500 | 0.3333 | 0.4615 |
| Race | Other | 65 | 0.8000 | 1.0000 | 0.8889 |

Complete categorical slice results are available in
slice_output.txt.

Undefined precision, recall, and F1 metrics are assigned
zero rather than being interpreted as perfect performance.

## Ethical Considerations

The dataset includes sensitive demographic attributes,
including race, sex, age, and native country.

Historical income patterns may reflect socioeconomic
inequality, discrimination, and unequal access to education
and employment opportunities.

The model may learn and reproduce these historical patterns.

Performance differences were observed across demographic
groups. For example, the positive-class recall for female
observations was 0.5669, compared with 0.6309 for male
observations.

Differences were also observed across racial categories.
However, subgroup metrics alone do not establish fairness
or demonstrate the cause of performance disparities.

Some demographic categories contain relatively few test
observations, making their performance estimates less
reliable.

The model should not be used to make consequential decisions
about individuals or to reinforce demographic stereotypes.

## Caveats and Recommendations

The dataset is historical and may not accurately represent
current income distributions, economic conditions, or
demographic populations.

The income threshold of $50,000 has not been adjusted for
inflation.

Class imbalance contributes to differences in performance
between the two income categories.

Unknown categorical values and small subgroup sample sizes
may affect model reliability.

The model was evaluated using one reproducible train-test
split. Additional cross-validation and external validation
would provide stronger evidence of generalizability.

Future improvements could include hyperparameter tuning,
class weighting, probability calibration, threshold
optimization, and additional fairness evaluation.

The model should be monitored for data drift and evaluated
on more recent, representative data before considering
any real-world application.

Serialized pickle artifacts should only be loaded from
trusted sources.
