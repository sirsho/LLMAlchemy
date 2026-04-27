from dotenv import load_dotenv
load_dotenv()  # load environment variables

import streamlit as st
import os
import google.generativeai as genai
from PIL import Image
from google.api_core.exceptions import ResourceExhausted

genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

available_models = list(genai.list_models())

supported_models = [
    m for m in available_models
    if any(method in ("generateContent", "generate_content") for method in m.supported_generation_methods)
]

if not supported_models:
    raise RuntimeError(
        "No available Gemini model supports generate_content/generateContent. "
        "Check your API version and run genai.list_models() to choose a supported model."
    )

# Prefer flash models for better rate limits
preferred = ["models/gemini-flash-latest", "models/gemini-2.5-flash", "models/gemini-pro-latest"]
selected_model_name = None
for name in preferred:
    for model in supported_models:
        if model.name == name:
            selected_model_name = name
            break
    if selected_model_name:
        break
if not selected_model_name:
    avoided = ["models/gemini-3.1-pro", "models/gemini-3-pro-preview"]
    for model in supported_models:
        if model.name not in avoided:
            selected_model_name = model.name
            break
    if not selected_model_name:
        selected_model_name = supported_models[0].name

model = genai.GenerativeModel(selected_model_name)

def get_gemini_response(prompt_text, image=None):
    try:
        if image:
            response = model.generate_content([prompt_text, image] if prompt_text else [image])
        else:
            response = model.generate_content(prompt_text)
        return response.text
    except ResourceExhausted:
        return (
            "Quota exceeded. You've hit the free tier limits for Gemini API. "
            "Please check your usage at https://ai.google.dev/gemini-api/docs/rate-limits "
            "or consider upgrading to a paid plan. Retry in a few minutes."
        )

st.set_page_config(page_title="Gemini Vision Demo")
st.header("Gemini Vision Application")

# Optional text input
prompt_text = st.text_input("Enter your prompt (optional):", key="prompt")

# Optional image upload
uploaded_file = st.file_uploader("Upload an image (optional)", type=["png", "jpg", "jpeg", "gif", "webp"])

submit = st.button("Submit")

if submit:
    image = None
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
    
    if not prompt_text and not image:
        st.warning("Please provide either a prompt or an image.")
    else:
        response = get_gemini_response(prompt_text, image)
        st.subheader("The response is")
        st.write(response)

with st.expander("Available models"):
    for m in available_models:
        st.write(f"{m.name} -> {m.supported_generation_methods}")