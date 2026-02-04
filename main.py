#load dataset from bigbio/pubmed_qa(HUGGING FACE)

#Fields contain in dataset:
#question -> input
#answer -> target label
#content

from datasets import load_dataset

dataset = load_dataset("pubmed_qa", "pqa_labeled")
#print(dataset["train"][0])




import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

df = pd.DataFrame(dataset["train"])


df = df[["question", "final_decision"]].dropna() # .dropna() remove all null row from table

# saving dataset local
df.to_csv("medical_dataset.csv", index=False)
print("Dataset saved as medical_dataset.csv")


X_text = df["question"]
y = df["final_decision"]

# text to vectors TF-IDF(Term Frequency - Inverse Document Frequency)
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(X_text)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MLP model (Backpropagation)
model = MLPClassifier(hidden_layer_sizes=(128,64),
                      activation='relu', #relu function operates by outputting the input directly if it is positive; otherwise, it outputs zero
                      solver='adam', #adam reduce the loss function during the training of neural networks, used for BP
                      max_iter=300)

model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))


"""
#sample:
#A patient reports chronic chest pain, blood in sputum, and unexplained weight loss.
#A patient presents with persistent cough and weight loss

new_case = ["A patient reports chronic chest pain, blood in sputum, and unexplained weight loss."]

new_vec = vectorizer.transform(new_case)

prediction = model.predict(new_vec)
print("Predicted Diagnosis:", prediction[0])
"""
