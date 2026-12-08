import streamlit as st
from dotenv import load_dotenv

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    SystemMessage,
    HumanMessage
)

import os

# ---------------- CONFIGURATION ----------------

load_dotenv()

st.set_page_config(
    page_title="Funny AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(
            content="You are a funny AI agent. "
                    "Give helpful answers with humor. "
                    "Keep conversations engaging."
        )
    ]

if "chat_count" not in st.session_state:
    st.session_state.chat_count = 0

if "model_name" not in st.session_state:
    st.session_state.model_name = "gemini-2.5-flash"

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("⚙️ Settings")

    st.write("Customize your AI assistant.")

    model_name = st.selectbox(
        "Choose Model",
        [
            "gemini-3.5-flash-lite",
            "gemini-3.8-flash",
        ],
        index=0
    )

    temperature = st.slider(
        "Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1
    )

    st.divider()

    st.metric(
        "Messages exchanged",
        st.session_state.chat_count
    )

    if st.button("🆕 New Chat", use_container_width=True):
        st.session_state.messages = [
            SystemMessage(
                content="You are a funny AI agent. "
                        "Give helpful answers with humor."
            )
        ]
        st.session_state.chat_count = 0
        st.rerun()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = [
            SystemMessage(
                content="You are a funny AI agent. "
                        "Give helpful answers with humor."
            )
        ]
        st.session_state.chat_count = 0
        st.rerun()

    st.divider()

    st.caption("Powered by LangChain + Google Gemini")

# ---------------- MAIN UI ----------------

st.title("🤖 Funny AI Assistant")

st.caption(
    "Your personal AI assistant, but with a sense of humor!"
)

st.divider()

# ---------------- INITIALIZE MODEL ----------------

@st.cache_resource
def get_model(model_name, temperature):

    return init_chat_model(
        model_name,
        model_provider="google_genai",
        temperature=temperature
    )

# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user", avatar="🧑"):
            st.markdown(message.content)

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(message.content)

# ---------------- CHAT INPUT ----------------

prompt = st.chat_input("Ask me anything...")

if prompt:

    # Display user message
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # Initialize model and generate response
    try:

        model = get_model(model_name, temperature)

        with st.chat_message("assistant", avatar="🤖"):

            with st.spinner("Thinking... 🤔"):

                response = model.invoke(
                    st.session_state.messages
                )

                answer = response.text

                if isinstance(answer, list):
                    answer = "\n".join(
                        str(part) for part in answer
                    )

                st.markdown(answer)

        # Save AI response
        st.session_state.messages.append(
            AIMessage(content=answer)
        )

        st.session_state.chat_count += 1

    except Exception as e:

        st.error(f"Something went wrong: {str(e)}")
