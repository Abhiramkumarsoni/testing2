import streamlit as st
import pandas as pd
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# Streamlit page
st.set_page_config(page_title="Sentiment Analysis", page_icon="💬")
st.title("💬 Sentiment Analysis")
st.write("Enter a sentence to predict its sentiment.")

# Dataset from the notebook
data = {
    "review": [
        "The movie was great",
        "The movie was okay",
        "The movie was terrible",
        "I loved the movie",
        "I hated the movie",
        "I enjoyed the movie",
        "The movie was fantastic",
    ],
    "sentiment": [1, 1, 0, 1, 0, 1, 1],
}
df = pd.DataFrame(data)

# Download required NLTK resources
@st.cache_resource
def setup_nltk():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("stopwords", quiet=True)
    return WordNetLemmatizer(), set(stopwords.words("english"))

lemmatizer, stop_words = setup_nltk()

# Preprocessing function from the notebook
def prepprocess_text(text):
    tokens = nltk.word_tokenize(text)
    tokens = [
        lemmatizer.lemmatize(token.lower())
        for token in tokens
        if token.lower() not in stop_words
    ]
    return " ".join(tokens)

# Train model using the notebook's approach
@st.cache_resource
def train_model():
    df["processed"] = df["review"].apply(prepprocess_text)
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["processed"])
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LogisticRegression()
    model.fit(X_train, y_train)
    return vectorizer, model

vectorizer, model = train_model()

# User input
text = st.text_area("Enter your text", placeholder="I really enjoyed this movie!")

if st.button("Predict Sentiment"):
    if text.strip():
        processed_text = prepprocess_text(text)
        text_vector = vectorizer.transform([processed_text])
        prediction = model.predict(text_vector)[0]
        label = "Positive 😊" if prediction == 1 else "Negative 😞"

        if prediction == 1:
            st.success(f"Predicted Sentiment: {label}")
        else:
            st.error(f"Predicted Sentiment: {label}")
    else:
        st.warning("Please enter some text first.")
