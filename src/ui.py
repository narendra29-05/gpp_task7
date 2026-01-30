import streamlit as st
import requests

# Page config
st.set_page_config(page_title="AI Sentiment Analyzer", page_icon="🤖")

st.title("🎬 Movie Review Sentiment Analyzer")
st.markdown("Enter a movie review below, and the BERT model will tell you if it's Positive or Negative.")

# Input area
user_input = st.text_area("Review text:", placeholder="The cinematography was brilliant, but the plot was a bit slow...")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        with st.spinner("Analyzing..."):
            try:
                # Call our FastAPI backend
                # Note: 'api' is the hostname we will use in Docker Compose
                # For local testing, use http://127.0.0.1:8000/predict
                response = requests.post(
                    "http://127.0.0.1:8000/predict", 
                    json={"text": user_input}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    sentiment = result["sentiment"]
                    confidence = result["confidence"]

                    # Display results with nice formatting
                    if sentiment == "positive":
                        st.success(f"**Result: POSITIVE** (Confidence: {confidence:.2%})")
                    else:
                        st.error(f"**Result: NEGATIVE** (Confidence: {confidence:.2%})")
                else:
                    st.warning("Backend API is not responding correctly.")
            except Exception as e:
                st.error(f"Connection Error: {e}")
    else:
        st.info("Please enter some text first!")

st.divider()
st.caption("Powered by DistilBERT & FastAPI")