import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.ensemble import VotingClassifier

# Basic stopword list
stop_words = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're",
    "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he',
    'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's",
    'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are',
    'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do',
    'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because',
    'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against',
    'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below',
    'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
    'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how',
    'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's',
    't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now',
    'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn',
    "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't",
    'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn',
    "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't",
    'wouldn', "wouldn't"
}

# Load the datasets
df_real = pd.read_csv("True.csv")
df_fake = pd.read_csv("Fake.csv")

# Add labels
df_real['label'] = 1
df_fake['label'] = 0

# Combine and shuffle
df = pd.concat([df_real, df_fake], ignore_index=True)

# Combine title and text for richer context
df['combined'] = df['title'].astype(str) + " " + df['text'].astype(str)

# Preprocess function
def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text).lower())
    tokens = text.split()
    filtered = [word for word in tokens if word not in stop_words]
    return ' '.join(filtered)

# Apply preprocessing
df['clean_text'] = df['combined'].apply(preprocess)

# Vectorization with higher features and bigrams
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train models
nb = MultinomialNB()
svm = LinearSVC()
nb.fit(X_train, y_train)
svm.fit(X_train, y_train)

# Voting Classifier
voting_clf = VotingClassifier(estimators=[('nb', nb), ('svm', svm)], voting='hard')
voting_clf.fit(X_train, y_train)

# Accuracy
acc_nb = accuracy_score(y_test, nb.predict(X_test))
acc_svm = accuracy_score(y_test, svm.predict(X_test))
acc_vote = accuracy_score(y_test, voting_clf.predict(X_test))

print(f"Naive Bayes Accuracy: {acc_nb:.4f}")
print(f"SVM Accuracy: {acc_svm:.4f}")
print(f"Voting Classifier Accuracy: {acc_vote:.4f}")

# Prediction function
def predict_news(news_text):
    cleaned = preprocess(news_text)
    vect_text = vectorizer.transform([cleaned])
    pred = voting_clf.predict(vect_text)[0]
    return "REAL" if pred == 1 else "FAKE"

# User input loop
while True:
    user_input = input("\nEnter news text to check (or type 'exit' to quit):\n")
    if user_input.lower() == 'exit':
        break
    result = predict_news(user_input)
    print(f"Prediction: {result}")







