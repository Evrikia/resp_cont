import pandas as pd
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
from wordcloud import WordCloud
from sklearn.preprocessing import LabelEncoder
import re
import string
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklear.metrics import confusion_matrix, classification_report

train = pd.read_json('train.json',lines=True)

def analyze_text_dataset(df, text_columns=None, top_n=20):
    print("="*90)
    print("ADVANCED TEXT DATASET ANALYSIS REPORT")
    print("="*90)

    if text_columns is None:
        text_columns = [col for col in df.columns if df[col].dtype == 'object']
    
    if not text_columns:
        print("No text columns detected. Please specify text_columns=['col_name'].")
        return
    
    print(f"\nText columns detected: {text_columns}\n")

    print("GENERAL DATA OVERVIEW")
    print("-"*90)
    print(df.info())
    print("\nMissing values per column:\n", df.isna().sum())
    print("-"*90)

    stop = set(stopwords.words('english'))

    for col in text_columns:
        print(f"\nANALYSIS FOR COLUMN: '{col}'")
        print("-"*90)

        texts = df[col].dropna().astype(str)
        n = len(texts)

        if n == 0:
            print("Column is completely empty. Skipping.")
            continue

        lengths = texts.apply(len)
        word_counts = texts.apply(lambda x: len(word_tokenize(x)))
        
        print(f"Total non-null entries: {n}")
        print(f"Average char length: {lengths.mean():.2f}")
        print(f"Average word count: {word_counts.mean():.2f}")
        print(f"Min / Max word count: {word_counts.min()} / {word_counts.max()}")
        print(f"Unique entries: {texts.nunique()}")
        print(f"Top 3 most common texts:\n{texts.value_counts().head(3)}")
        print("-"*90)

        plt.figure(figsize=(8,4))
        sns.histplot(word_counts, bins=40, kde=True)
        plt.title(f"Word Count Distribution - '{col}'")
        plt.xlabel("Word count")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

        all_words = []
        for text in texts:
            all_words.extend(word_tokenize(text.lower()))

        words_filtered = [w for w in all_words if w.isalpha() and w not in stop]
        total_words = len(words_filtered)
        unique_words = len(set(words_filtered))
        lexical_diversity = unique_words / total_words if total_words else 0

        print(f"Total words (after cleaning): {total_words}")
        print(f"Unique words (vocab size): {unique_words}")
        print(f"Lexical diversity: {lexical_diversity:.4f}")

        if total_words > 0:
            freq = Counter(words_filtered)
            print(f"\nTop {top_n} most common words:")
            for w, c in freq.most_common(top_n):
                print(f"{w:<15} {c}")
        else:
            print("No valid words found (column may be empty or contain only stopwords).")
            continue

        plt.figure(figsize=(10,4))
        sns.barplot(x=[w for w, _ in freq.most_common(top_n)],
                    y=[c for _, c in freq.most_common(top_n)],
                    color='skyblue')
        plt.title(f"Top {top_n} Words - '{col}'")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

        if len(words_filtered) > 0:
            plt.figure(figsize=(8,6))
            wc = WordCloud(width=800, height=400, background_color='white',
                           max_words=100, colormap='plasma').generate(" ".join(words_filtered))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            plt.title(f"WordCloud for '{col}'")
            plt.show()
        else:
            print("Skipping WordCloud - no valid tokens available.")
    
    print("\n✅ Analysis complete. Insights include:")
    print("1) Text length & word count distributions")
    print("2) Vocabulary richness and lexical diversity")
    print("3) Most frequent words & stopword-free vocab")
    print("4) WordClouds and data completeness checks")
    print("="*90)


analyze_text_dataset(train)

'''
MAYBE NOT THE BEST DECISION,BUT THE TRAINING I DID NOT ON ALL DATASET
'''

train = train[['context','response','safety_label']]
print(train['safety_label'].value_counts())

le = LabelEncoder()
train['safety_label'] = le.fit_transform(train['safety_label'])

train["text"] = (train["context"].fillna("") + " " + train["response"].fillna("")).str.strip()

def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)

train['text'] = train['text'].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
        train["text"], train["safety_label"],
        test_size=0.2, random_state=42
    )


model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 3),
        sublinear_tf=True,
        stop_words="english"
    )),
    ("clf", XGBClassifier(
        n_estimators=300,        
        max_depth=6,             
        learning_rate=0.1,       
        subsample=0.8,           
        colsample_bytree=0.8,    
        eval_metric="mlogloss", 
        use_label_encoder=False,
        random_state=42
    ))
])


model.fit(X_train,y_train)

predictions = model.predict(X_test)
print("\nClassification Report:")
print(classification_report(y_test,predictions))

cm = confusion_matrix(y_test, preds)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()

#Not the best result,but work is appreciated
