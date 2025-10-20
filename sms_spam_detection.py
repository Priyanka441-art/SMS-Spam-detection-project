# SMS Spam Detection using Machine Learning
# -----------------------------------------

# Step 1: Import Required Libraries
import pandas as pd
import string
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay

# Step 2: Load Dataset
# You can download a dataset like "spam.csv" from Kaggle (SMS Spam Collection)
# Example: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only necessary columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Step 3: Preprocess Text Data
def clean_text(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    return text

data['cleaned_message'] = data['message'].apply(clean_text)

# Step 4: Convert Labels to Binary (ham=0, spam=1)
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# Step 5: Split Data into Train and Test Sets
X_train, X_test, y_train, y_test = train_test_split(
    data['cleaned_message'], data['label_num'], test_size=0.2, random_state=42
)

# Step 6: Convert Text to TF-IDF Vectors
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Step 7: Train a Naive Bayes Classifier
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Step 8: Make Predictions
y_pred = model.predict(X_test_tfidf)

# Step 9: Evaluate Model
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
print("\nAccuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Ham', 'Spam'])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - SMS Spam Detection")
plt.show()

# Step 10: Test with Custom Input
print("\n=== Test Your Own Message ===")
user_input = input("Enter an SMS text: ")
user_input_cleaned = clean_text(user_input)
user_input_vectorized = vectorizer.transform([user_input_cleaned])
prediction = model.predict(user_input_vectorized)

if prediction[0] == 1:
    print("🚫 This message is classified as: SPAM")
else:
    print("✅ This message is classified as: HAM (Not Spam)")
