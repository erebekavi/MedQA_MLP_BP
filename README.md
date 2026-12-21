# Medical Question Answering System using MLP and Backpropagation

A machine learning-based **Medical Question Answering System** that uses **TF-IDF text vectorization** and a **Multilayer Perceptron (MLP)** neural network trained with the **Backpropagation algorithm** to classify medical questions into three categories: **YES, NO, and MAYBE**.

The project uses the **PubMedQA (pqa_labeled) dataset** from Hugging Face.

## Overview

Medical question answering is a challenging natural language processing problem because medical questions can contain complex terminology and relationships.

This project demonstrates how a traditional neural-network architecture can be applied to medical text classification.

The system follows this pipeline:

```text
Medical Question
       ↓
Text Preprocessing
       ↓
TF-IDF Vectorization
       ↓
MLP Neural Network
       ↓
Hidden Layer 1 — 128 Neurons
       ↓
Hidden Layer 2 — 64 Neurons
       ↓
Output Layer
       ↓
YES / NO / MAYBE
```

The architecture uses two hidden layers with **128 and 64 neurons**, followed by a three-class output layer.

## Objectives

- Load a real-world medical dataset from Hugging Face
- Clean and preprocess medical question data
- Convert text into numerical features using TF-IDF
- Train a Multilayer Perceptron classifier
- Apply Backpropagation for neural-network learning
- Evaluate model performance
- Predict classifications for new medical questions

## Dataset

The project uses the **PubMedQA `pqa_labeled` dataset**.

The dataset contains:

- `question`
- `final_decision`
- `context`
- `long_answer`

For this implementation:

- **Input:** `question`
- **Target:** `final_decision`

The processed dataset is stored locally as:

```text
medical_dataset.csv
```



## Classes

The model performs three-class classification:

| Class | Meaning |
|---|---|
| `YES` | The medical question has a positive/affirmative decision |
| `NO` | The medical question has a negative decision |
| `MAYBE` | The available evidence does not provide a definitive answer |

## Methodology

### 1. Dataset Loading

The dataset is loaded from Hugging Face using the `datasets` library.

### 2. Data Preprocessing

Required columns are selected and missing values are removed. The processed data is then stored as a CSV file.

### 3. TF-IDF Vectorization

Medical questions are converted from text into numerical feature vectors using **Term Frequency–Inverse Document Frequency (TF-IDF)**.

### 4. Train-Test Split

The processed dataset is divided into training and testing subsets.

### 5. MLP Training

A Multilayer Perceptron classifier is trained using:

- ReLU activation
- Adam optimizer
- 300 iterations
- Two hidden layers
- 128 neurons in the first hidden layer
- 64 neurons in the second hidden layer



## Backpropagation

The neural network learns through the Backpropagation algorithm.

The general process is:

```text
Initialize Weights
       ↓
Forward Propagation
       ↓
Calculate Error
       ↓
Backward Propagation
       ↓
Update Weights & Bias
       ↓
Repeat
```

The process continues until the prediction error is minimized.

## Example

### Input

```text
A patient reports chronic chest pain, blood in sputum,
and unexplained weight loss.
```

### Prediction

```text
YES
```

This demonstrates how the trained model can classify a new medical question based on learned patterns in the dataset.

## Technologies Used

- Python
- Machine Learning
- Natural Language Processing
- Scikit-learn
- TF-IDF
- Multilayer Perceptron
- Backpropagation
- Hugging Face Datasets
- PubMedQA
- Pandas
- NumPy

## Project Structure

```text
medical-question-answering-mlp/
│
├── README.md
├── medical_dataset.csv
├── requirements.txt
├── data/
│   └── medical_dataset.csv
├── notebooks/
│   └── medical_question_answering.ipynb
├── src/
│   ├── data_preprocessing.py
│   ├── train.py
│   └── predict.py
└── models/
    └── trained_model.pkl
```

> The structure above represents a recommended organization for the project. Include only files that are actually present in your repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/medical-question-answering-mlp.git
cd medical-question-answering-mlp
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the environment.

### Windows

```bash
venv\Scripts\activate
```

### Linux/macOS

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the training pipeline:

```bash
python main.py
```

Train and classify a new question:

```bash
python main.py --question "Can tailored interventions increase mammography use among HMO women?"
```

The existing `medical_dataset.csv` is used by default. To refresh it from Hugging Face:

```bash
python main.py --download
```

When downloaded from Hugging Face, the model uses both the PubMedQA question and
supporting context. The older two-column CSV can still be used, but it will show
a warning and train on questions only.

The trained TF-IDF vectorizer and MLP are saved to `models/medical_qa_pipeline.joblib`.

## Web interface

After training the model, start the local interface and prediction API:

```bash
python web/server.py
```

Open <http://127.0.0.1:8000> in a browser. The web form sends questions to the
saved pipeline; it does not make medical diagnoses and should not receive
personal health information.

## GitHub Pages

The repository includes a workflow at `.github/workflows/pages.yml` that
publishes the static `web/` folder on every push to `main` or `master`. In the
repository settings, open **Pages**, select **GitHub Actions** as the source,
and push the repository. The hosted page can display the interface, but the
Python prediction API cannot run on GitHub Pages; use the local server above
for live model predictions.

## Results

The trained model successfully classified medical questions into the three target categories:

```text
YES
NO
MAYBE
```

The project demonstrates that an MLP combined with TF-IDF features can be used for medical text classification.

## Limitations

This project is an **academic machine learning prototype** and should not be used as a replacement for qualified medical professionals.

The model performs classification based on patterns learned from the dataset. It does not provide clinical diagnosis, personalized medical advice, or guaranteed medically accurate recommendations.

## Future Improvements

Possible improvements include:

- Use transformer-based models such as BERT or BioBERT
- Implement contextual embeddings
- Add explainable AI techniques
- Improve preprocessing for medical terminology
- Compare MLP performance with traditional ML algorithms
- Compare against transformer-based architectures
- Add confidence scores
- Develop a web-based interface
- Integrate retrieval-augmented generation for evidence-based responses
- Evaluate the system using additional medical QA datasets

## Research Context

This project explores the application of Artificial Neural Networks to healthcare-related text classification and demonstrates the use of an MLP trained using Backpropagation for medical question answering.

## Author

**Nithveen Kavi P**

B.Sc. Artificial Intelligence & Machine Learning

SRM Institute of Science and Technology

## Disclaimer

This project is developed for **educational and research purposes only**.

It is not a medical diagnostic system and should not be used to make real-world healthcare decisions.

## License

This project can be released under the **MIT License**. Add a `LICENSE` file to the repository if you choose to use this license.
