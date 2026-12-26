
import streamlit as st
import joblib

# Load the trained machine learning model
model = joblib.load("fake_news_model.pkl")

# Configure the website
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

# Website heading
st.title("📰 Fake News Detection System")

st.write(
    "Enter a news article below to analyse "
    "whether it is potentially fake or real."
)

st.divider()

# Input box
news_text = st.text_area(
    "Paste your news article here:",
    height=250,
    placeholder="Enter the news article..."
)

# Analyse button
if st.button("Analyse News", type="primary"):

    if news_text.strip() == "":
        st.warning("Please enter some news text first.")

    else:
        # Make prediction
        prediction = model.predict([news_text])[0]

        # Display result
        if prediction == 0:
            st.error("⚠️ Prediction: Potentially FAKE NEWS")

        else:
            st.success("✅ Prediction: Potentially REAL NEWS")

        st.caption(
            "This prediction is based on patterns learned "
            "from the training dataset. It is not independent "
            "fact-checking or proof of authenticity."
        )

st.divider()

st.write("Developed using Python, NLP and Machine Learning.")
st.divider()

st.subheader("About This Project")

st.write("""
This Fake News Detection System uses Machine Learning
and Natural Language Processing to analyse news articles.

It uses TF-IDF and Logistic Regression to predict
whether the submitted article is potentially fake or real.
""")

st.warning(
    "Disclaimer: This application provides predictions "
    "based on training data. It does not verify news facts. "
    "Always check reliable sources before trusting a news article."
)

st.caption("Developed using Python, NLP, Machine Learning and Streamlit.")
st.divider()

st.subheader("About This Project")

st.write("""
This Fake News Detection System uses Machine Learning
and Natural Language Processing to analyse news articles.

It uses TF-IDF and Logistic Regression to predict
whether the submitted article is potentially fake or real.
""")

st.warning(
    "Disclaimer: This application provides predictions "
    "based on training data. It does not verify news facts. "
    "Always check reliable sources before trusting a news article."
)

st.caption("Developed using Python, NLP, Machine Learning and Streamlit.")