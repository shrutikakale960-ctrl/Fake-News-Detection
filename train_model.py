
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Step 1: Load the datasets
fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")

# Step 2: Assign labels
fake["label"] = 0
real["label"] = 1

# Step 3: Combine both datasets
data = pd.concat([fake, real], ignore_index=True)

# Step 4: Prepare news text
data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")

data["content"] = data["title"] + " " + data["text"]

# Step 5: Remove empty and duplicate records
data = data[data["content"].str.strip() != ""]
data = data.drop_duplicates(subset=["content"])

# Step 6: Separate input and output
X = data["content"]
y = data["label"]

# Step 7: Divide data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 8: Create the machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        max_df=0.7
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Step 9: Train the model
print("Training the model...")
model.fit(X_train, y_train)

# Step 10: Test the model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Fake News", "Real News"]
))

# Step 11: Save the trained model
joblib.dump(model, "fake_news_model.pkl")

print("\nModel saved successfully!")
