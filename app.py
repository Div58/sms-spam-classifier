import streamlit as st
import pickle
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# --- NLTK Resource Downloads ---
# These downloads are necessary for the text preprocessing functions
nltk.download('stopwords')
nltk.download('punkt')
# This specific download is added to fix the 'punkt_tab' LookupError
nltk.download('punkt_tab') 

ps = PorterStemmer()

# --- Load Assets ---
# Ensure these files (vectorizer.pkl and model.pkl) are in the same directory!
try:
    tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
except FileNotFoundError:
    st.error("Error: Model files 'vectorizer.pkl' or 'model.pkl' not found.")
    st.stop()


def transform_text(text):
    """
    Cleans and processes the input text for model prediction.
    Steps: Lowercase -> Tokenize -> Stemming -> Stopword/Punctuation removal.
    """
    text = text.lower()
    # 1. Tokenization
    words = nltk.word_tokenize(text)
    
    # 2. Stemming and filtering
    words = [
        ps.stem(word) 
        for word in words 
        if word.isalnum() and word not in stopwords.words('english')
    ]
    
    return " ".join(words)

# --- Streamlit UI ---

st.title("📧 Email/SMS Spam Classifier")
st.markdown("Enter an email or SMS message below and click 'Predict' to check if it's spam.")

input_sms = st.text_area("Enter the message here:", height=150)

if st.button('Predict'):
    if input_sms.strip() != "":
        # 1. Preprocess
        transformed_sms = transform_text(input_sms)
        
        # 2. Vectorize (Transform into a numerical feature vector)
        vector_input = tfidf.transform([transformed_sms])
        
        # 3. Predict
        result = model.predict(vector_input)[0]
        
        # 4. Display result
        st.subheader("Prediction Result")
        if result == 1:
            st.error("⚠️ This message is highly likely Spam!")
        else:
            st.success("✅ This message seems Safe (Ham).")
    else:
        st.warning("Please enter a message to classify.")
