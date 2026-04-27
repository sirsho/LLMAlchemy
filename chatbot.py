from dotenv import load_dotenv
load_dotenv()  # load environment variables

import os
import streamlit as st
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted
from typing import List, Dict, Optional


class Chatbot:
    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None, system_prompt: Optional[str] = None):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError("GOOGLE_API_KEY is required to run the chatbot.")

        genai.configure(api_key=self.api_key)
        self.available_models = list(genai.list_models())
        self.model_name = model_name or self._pick_default_model()
        self.model = genai.GenerativeModel(self.model_name)
        self.system_prompt = system_prompt or "You are a helpful assistant."
        self.history: List[Dict[str, str]] = []

    def _pick_default_model(self) -> str:
        supported = [
            m for m in self.available_models
            if any(method in ("generateContent", "generate_content") for method in m.supported_generation_methods)
        ]
        if not supported:
            raise RuntimeError(
                "No available Gemini model supports generate_content/generateContent. "
                "Check your API version and run genai.list_models() to choose a supported model."
            )

        preferred = [
            "models/gemini-flash-latest",
            "models/gemini-2.5-flash",
            "models/gemini-pro-latest",
            "models/gemini-2.5-pro",
            "models/gemini-2.0-flash",
        ]
        for name in preferred:
            for model in supported:
                if model.name == name:
                    return name
        # Avoid models that might hit limits quickly
        avoided = ["models/gemini-3.1-pro", "models/gemini-3-pro-preview"]
        for model in supported:
            if model.name not in avoided:
                return model.name
        return supported[0].name

    def _build_prompt(self, user_message: str) -> str:
        prompt_parts = [self.system_prompt.strip()]
        for turn in self.history:
            prompt_parts.append(f"User: {turn['user']}\nAssistant: {turn['assistant']}")
        prompt_parts.append(f"User: {user_message}\nAssistant:")
        return "\n\n".join(prompt_parts)

    def ask(self, user_message: str) -> str:
        prompt = self._build_prompt(user_message)
        try:
            response = self.model.generate_content(prompt)
            text = getattr(response, "text", str(response))
            self.history.append({"user": user_message, "assistant": text})
            return text
        except ResourceExhausted as e:
            error_msg = (
                "Quota exceeded. You've hit the free tier limits for Gemini API. "
                "Please check your usage at https://ai.google.dev/gemini-api/docs/rate-limits "
                "or consider upgrading to a paid plan. Retry in a few minutes."
            )
            self.history.append({"user": user_message, "assistant": error_msg})
            return error_msg

    def clear_history(self) -> None:
        self.history = []

    def get_history(self) -> List[Dict[str, str]]:
        return self.history


CHAT_STYLE = """
<style>
    .chat-container {background: linear-gradient(135deg, #141E30 0%, #243B55 100%); padding: 24px; border-radius: 24px;}
    .chat-message {border-radius: 18px; padding: 18px; margin-bottom: 12px; max-width: 85%;}
    .chat-user {background: #2E7DFF; color: white; margin-left: auto; text-align: right;}
    .chat-assistant {background: #F3F4F6; color: #111827; margin-right: auto;}
    .chat-meta {font-size: 12px; color: #94A3B8; margin-bottom: 8px;}
    .chat-topbar {background: rgba(255,255,255,0.08); padding: 18px; border-radius: 18px; margin-bottom: 20px;}
    .chat-title {font-size: 32px; font-weight: 700; margin: 0;}
    .chat-subtitle {color: #CBD5E1; margin: 4px 0 0;}
</style>
"""


def render_chat_history(history: List[Dict[str, str]]) -> None:
    for turn in history:
        st.markdown(
            f"<div class='chat-meta'>You</div><div class='chat-message chat-user'>{turn['user']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='chat-meta'>Gemini</div><div class='chat-message chat-assistant'>{turn['assistant']}</div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="Gemini Chatbot", page_icon="💬", layout="wide")
    st.markdown(CHAT_STYLE, unsafe_allow_html=True)

    if "chatbot" not in st.session_state:
        st.session_state.chatbot = Chatbot()
    chatbot: Chatbot = st.session_state.chatbot

    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = chatbot.system_prompt

    st.markdown(
        "<div class='chat-topbar'><h1 class='chat-title'>Sirsho's Chatbot</h1><p class='chat-subtitle'>A conversational assistant with message history and a polished UI.</p></div>",
        unsafe_allow_html=True,
    )

    sidebar = st.sidebar
    sidebar.header("Chat Settings")
    st.session_state.system_prompt = sidebar.text_area(
        "System prompt",
        value=st.session_state.system_prompt,
        height=140,
        help="This prompt shapes the assistant's behavior for the entire conversation.",
    )

    model_names = [m.name for m in chatbot.available_models if any(method in ("generateContent", "generate_content") for method in m.supported_generation_methods)]
    selected = sidebar.selectbox("Model", model_names, index=model_names.index(chatbot.model_name) if chatbot.model_name in model_names else 0)
    if selected != chatbot.model_name:
        st.session_state.chatbot = Chatbot(model_name=selected, system_prompt=st.session_state.system_prompt)
        chatbot = st.session_state.chatbot

    if sidebar.button("Clear chat history"):
        chatbot.clear_history()
        st.rerun()

    sidebar.markdown("---")
    sidebar.write(f"**Current model:** {chatbot.model_name}")
    sidebar.write("Use the text input below to chat with Gemini.")

    with st.container():
        render_chat_history(chatbot.get_history())

        if "user_input" not in st.session_state:
            st.session_state.user_input = ""

        user_input = st.text_area("Your message", value=st.session_state.user_input, key="chat_input", placeholder="Ask a question or continue the conversation...")
        if st.button("Send"):
            if not user_input.strip():
                st.warning("Type a message before sending.")
            else:
                chatbot.system_prompt = st.session_state.system_prompt
                response = chatbot.ask(user_input.strip())
                st.session_state.user_input = ""
                st.rerun()

    with st.expander("Model capabilities"):
        for model in chatbot.available_models:
            if any(method in ("generateContent", "generate_content") for method in model.supported_generation_methods):
                st.write(f"**{model.name}** → {model.supported_generation_methods}")


if __name__ == "__main__":
    main()
