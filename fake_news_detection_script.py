
# import pandas as pd
# import re
# import nltk
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.svm import LinearSVC
# from sklearn.metrics import accuracy_score, classification_report
# from nltk.corpus import stopwords

# # Step 2: Download stopwords
# nltk.download('stopwords')
# stop_words = stopwords.words('english')

# # Step 3: Load the dataset
# df = pd.read_csv("fake_or_real_news.csv")

# # Step 4: Check original label distribution
# print("Original labels in the dataset:")
# print(df['label'].value_counts())

# # Step 5: Clean and map labels
# df['label'] = df['label'].str.strip().str.upper()  # Normalize label formatting
# y = df['label'].map({'FAKE': 0, 'REAL': 1})  # Encode: FAKE = 0, REAL = 1

# # Check encoded labels
# print("Encoded labels:")
# print(y.value_counts())

# # Step 6: Preprocess the text column
# def preprocess(text):
#     text = re.sub('[^a-zA-Z]', ' ', str(text).lower())
#     tokens = text.split()
#     filtered = [word for word in tokens if word not in stop_words]
#     return ' '.join(filtered)

# df['clean_text'] = df['text'].apply(preprocess)

# # Step 7: Extract features using TF-IDF
# vectorizer = TfidfVectorizer(max_features=5000)
# X = vectorizer.fit_transform(df['clean_text'])

# # Step 8: Split the dataset (use stratify to keep both classes in train/test)
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # Step 9: Train Naive Bayes Model
# nb = MultinomialNB()
# nb.fit(X_train, y_train)
# y_pred_nb = nb.predict(X_test)

# print("\n--- Naive Bayes Results ---")
# print("Accuracy:", accuracy_score(y_test, y_pred_nb))
# print("Report:\n", classification_report(y_test, y_pred_nb))

# # Step 10: Train SVM Model
# svm = LinearSVC()
# svm.fit(X_train, y_train)
# y_pred_svm = svm.predict(X_test)

# print("\n--- SVM Results ---")
# print("Accuracy:", accuracy_score(y_test, y_pred_svm))
# print("Report:\n", classification_report(y_test, y_pred_svm))
# def predict_news_labels(new_texts, vectorizer, nb_model, svm_model):
#     # Function body as given earlier...
#     cleaned_texts = [preprocess(text) for text in new_texts]
#     X_new = vectorizer.transform(cleaned_texts)
#     preds_nb = nb_model.predict(X_new)
#     preds_svm = svm_model.predict(X_new)
#     label_map = {0: 'FAKE', 1: 'REAL'}
#     preds_nb_str = [label_map[p] for p in preds_nb]
#     preds_svm_str = [label_map[p] for p in preds_svm]
#     return {
#         'Naive_Bayes': preds_nb_str,
#         'SVM': preds_svm_str
#     }

# # --------------------
# # Then add your example testing code here
# new_news_samples = [
#     "The government has announced a new healthcare initiative.",
#     "Shocking! Celebrities caught in a secret scandal."
# ]

# results = predict_news_labels(new_news_samples, vectorizer, nb, svm)

# for i, text in enumerate(new_news_samples):
#     print(f"News: {text}")
#     print(f"Naive Bayes Prediction: {results['Naive_Bayes'][i]}")
#     print(f"SVM Prediction: {results['SVM'][i]}")
#     print()




# import pandas as pd
# import re
# import nltk
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.svm import LinearSVC
# from sklearn.metrics import accuracy_score
# from nltk.corpus import stopwords

# # Download stopwords once
# nltk.download('stopwords')
# stop_words = stopwords.words('english')

# # Load dataset
# df = pd.read_csv("fake_or_real_news.csv")

# # Clean and map labels
# df['label'] = df['label'].str.strip().str.upper()
# y = df['label'].map({'FAKE': 0, 'REAL': 1})

# # Preprocess text
# def preprocess(text):
#     text = re.sub('[^a-zA-Z]', ' ', str(text).lower())
#     tokens = text.split()
#     filtered = [word for word in tokens if word not in stop_words]
#     return ' '.join(filtered)

# df['clean_text'] = df['text'].apply(preprocess)

# # TF-IDF vectorization
# vectorizer = TfidfVectorizer(max_features=5000)
# X = vectorizer.fit_transform(df['clean_text'])

# # Split data
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # Train Naive Bayes
# nb = MultinomialNB()
# nb.fit(X_train, y_train)
# y_pred_nb = nb.predict(X_test)
# print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))

# # Train SVM
# svm = LinearSVC()
# svm.fit(X_train, y_train)
# y_pred_svm = svm.predict(X_test)
# print("SVM Accuracy:", accuracy_score(y_test, y_pred_svm))


# # Function to predict single input news text
# def predict_single_news(news_text, vectorizer, nb_model, svm_model):
#     cleaned = preprocess(news_text)
#     vect = vectorizer.transform([cleaned])
#     pred_nb = nb_model.predict(vect)[0]
#     pred_svm = svm_model.predict(vect)[0]
#     label_map = {0: 'FAKE', 1: 'REAL'}
#     print("\nPrediction Results:")
#     print("Naive Bayes says:", label_map[pred_nb])
#     print("SVM says:", label_map[pred_svm])

# # Interactive input loop
# while True:
#     user_input = input("\nEnter a news article to check (or type 'exit' to quit):\n")
#     if user_input.strip().lower() == 'exit':
#         print("Exiting...")
#         break
#     predict_single_news(user_input, vectorizer, nb, svm)


# import pandas as pd
# import re
# import nltk
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.svm import LinearSVC
# from sklearn.metrics import accuracy_score
# from sklearn.ensemble import VotingClassifier
# from nltk.corpus import stopwords

# # Download stopwords once
# nltk.download('stopwords')
# stop_words = stopwords.words('english')

# # Load dataset
# df = pd.read_csv("fake_or_real_news.csv")

# # Preprocess labels
# df['label'] = df['label'].str.strip().str.upper()
# y = df['label'].map({'FAKE': 0, 'REAL': 1})

# # Text cleaning function
# def preprocess(text):
#     text = re.sub('[^a-zA-Z]', ' ', str(text).lower())
#     tokens = text.split()
#     filtered = [word for word in tokens if word not in stop_words]
#     return ' '.join(filtered)

# df['clean_text'] = df['text'].apply(preprocess)

# # TF-IDF features
# vectorizer = TfidfVectorizer(max_features=5000)
# X = vectorizer.fit_transform(df['clean_text'])

# # Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # Initialize models
# nb = MultinomialNB()
# svm = LinearSVC()

# # Train Naive Bayes
# nb.fit(X_train, y_train)
# y_pred_nb = nb.predict(X_test)
# acc_nb = accuracy_score(y_test, y_pred_nb)

# # Train SVM
# svm.fit(X_train, y_train)
# y_pred_svm = svm.predict(X_test)
# acc_svm = accuracy_score(y_test, y_pred_svm)

# # Create Voting Classifier (hard voting)
# voting_clf = VotingClassifier(
#     estimators=[('nb', nb), ('svm', svm)],
#     voting='hard'
# )

# # Train voting classifier
# voting_clf.fit(X_train, y_train)
# y_pred_vote = voting_clf.predict(X_test)
# acc_vote = accuracy_score(y_test, y_pred_vote)

# # Print accuracies
# print(f"Naive Bayes Accuracy: {acc_nb:.4f}")
# print(f"SVM Accuracy: {acc_svm:.4f}")
# print(f"Voting Classifier Accuracy (Hybrid): {acc_vote:.4f}")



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













