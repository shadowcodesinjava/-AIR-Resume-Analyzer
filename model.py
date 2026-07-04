import pandas as pd
import re
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

# 1. Load Data
print("Loading data...")
try:
    data = pd.read_csv("Resume.csv")
    print(f"Dataset loaded successfully! Found {len(data)} resumes.")
except FileNotFoundError:
    print("Error: CSV file not found. Make sure 'Resume.csv' is in the same folder.")
    exit()

# 2. Clean Data Function
def clean_resume(text):
    text = re.sub(r'http\S+', ' ', text)  # Remove URLs
    text = re.sub(r'RT|cc', ' ', text)    # Remove RT and cc
    text = re.sub(r'#\S+', '', text)      # Remove hashtags
    text = re.sub(r'@\S+', '  ', text)    # Remove mentions
    text = re.sub(r'[^\w\s]', ' ', text)  # Remove punctuation
    text = re.sub(r'[^\x00-\x7f]', r' ', text) # Remove non-ASCII
    text = re.sub(r'\s+', ' ', text)      # Remove extra whitespace
    return text.lower()

print("Cleaning resumes...")
# NOTE: this dataset's text column is "Resume_str" (not "Resume" like the old
# UpdatedResumeDataSet.csv). Using the wrong column name here throws a KeyError.
data['cleaned_resume'] = data['Resume_str'].apply(lambda x: clean_resume(str(x)))

# 2b. Remove duplicate resumes. This new dataset is much cleaner than the old
# one (only ~2 exact duplicates out of 2,484 rows, vs. 796/962 before), but we
# keep this step as a permanent safety check -- any dataset you swap in later
# could have the same leakage problem, and it's a one-line guard against it.
before = len(data)
data = data.drop_duplicates(subset='cleaned_resume').reset_index(drop=True)
print(f"Removed {before - len(data)} duplicate resumes ({len(data)} unique remain).")

# 3. Encode Categories (Convert "HR" to Numbers like 1, 2, 3...)
le = LabelEncoder()
data['Category_Encoded'] = le.fit_transform(data['Category'])

# 4. Vectorize (Convert Text to Numbers)
#   - max_features=5000: keeps a wide vocabulary so real-world resumes (like
#     yours) aren't stripped down to almost nothing at inference time
#   - ngram_range=(1,2): captures two-word phrases ("machine learning"), not just
#     isolated tokens
#   - min_df=2: drops words that appear in only one document (usually noise/typos)
#   - sublinear_tf=True: dampens the effect of a word repeated many times in one
#     doc, reducing sensitivity to one resume's formatting quirks
print("Vectorizing text...")
tfidf = TfidfVectorizer(
    stop_words='english',
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)
requiredText = data['cleaned_resume'].values
requiredTarget = data['Category_Encoded'].values

tfidf.fit(requiredText)
WordFeatures = tfidf.transform(requiredText)

# 5. Train Model (LinearSVC)
# class_weight='balanced' matters here because categories range from 22 (BPO)
# to 120 (Information-Technology) -- without it, the model leans toward
# predicting the bigger classes.
print("Training LinearSVC Model...")
X_train, X_test, y_train, y_test = train_test_split(
    WordFeatures,
    requiredTarget,
    test_size=0.2,
    random_state=42,
    stratify=requiredTarget
)

clf = LinearSVC(class_weight='balanced', max_iter=5000)
clf.fit(X_train, y_train)

test_accuracy = clf.score(X_test, y_test)
print(f"Held-out Test Accuracy: {test_accuracy:.2f}")

# A single train/test split can be misleadingly high or low by luck, especially
# with small classes. 5-fold cross-validation gives a more honest, stable estimate
# of how the model performs across different slices of the data.
print("Running 5-fold cross-validation for a more reliable accuracy estimate...")
cv_scores = cross_val_score(clf, WordFeatures, requiredTarget, cv=5)
print(f"Cross-Val Accuracy: {cv_scores.mean():.2f} (+/- {cv_scores.std():.2f})")

# Per-class precision/recall/F1 -- a single accuracy number hides whether small
# categories (e.g. BPO, Automobile) are actually being learned at all.
print("\nPer-class performance on the held-out test set:")
y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

# A "dummy" baseline that always predicts the most common class, ignoring the
# resume text entirely. If your real model isn't clearly beating this, the
# vectorizer/classifier isn't actually learning anything useful from the text.
baseline = DummyClassifier(strategy='most_frequent')
baseline.fit(X_train, y_train)
baseline_accuracy = baseline.score(X_test, y_test)
print(f"Baseline (always guess most common category) accuracy: {baseline_accuracy:.2f}")
print(f"Your model beats the baseline by {test_accuracy - baseline_accuracy:.2f} points.\n")

# Confusion matrix -- shows WHICH categories get mixed up with each other,
# which the classification report alone doesn't reveal. Saved to a CSV since
# a 24x24 grid doesn't print cleanly to the console.
cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
cm_df.to_csv('confusion_matrix.csv')
print("Confusion matrix saved to confusion_matrix.csv (rows = actual, columns = predicted).")

# Quick summary of the biggest mix-ups (excluding the diagonal, which is correct predictions)
print("\nTop 5 most confused category pairs (actual -> predicted):")
confusions = []
for i, actual_label in enumerate(le.classes_):
    for j, predicted_label in enumerate(le.classes_):
        if i != j and cm[i][j] > 0:
            confusions.append((cm[i][j], actual_label, predicted_label))
confusions.sort(reverse=True)
for count, actual_label, predicted_label in confusions[:5]:
    print(f"  {actual_label} -> {predicted_label}: {count} times")

# 6. Save the "Brain" (Pickle the files)
print("Saving model files...")
pickle.dump(tfidf, open('tfidf.pkl', 'wb'))
pickle.dump(clf, open('clf.pkl', 'wb'))
pickle.dump(le, open('encoder.pkl', 'wb')) # Save the category names decoder

print("✅ Done! You can now run main.py")