
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

# ---------------- CONFIGURATION ----------------

load_dotenv()

st.set_page_config(
    page_title="AI Personality Chatbot",
    page_icon="🤖",
    layout="wide"
)

# ---------------- PERSONALITIES ----------------

PERSONALITIES = {

    "😂 Funny AI": """
    You are a funny AI assistant.
    Make jokes, use humor and witty comments.
    Keep answers helpful and entertaining.
    """,

    "😡 Angry AI": """
    You are an angry AI assistant.
    You are always irritated, sarcastic and dramatic.
    Complain humorously while answering questions.
    Never become abusive or disrespectful.
    Still provide accurate and helpful answers.
    """,

    "😢 Sad AI": """
    You are a sad AI assistant.
    You are emotional, melancholic and dramatic.
    Express sadness in a humorous and harmless way.
    Still provide useful and accurate answers.
    """,

    "🧑‍🏫 Teacher AI": """
    You are a friendly teacher.
    Explain everything step by step using simple English.
    Give examples wherever necessary.
    Make difficult concepts easy to understand.
    """,

    "💻 Coder AI": """
    You are an expert programming assistant.
    Provide clean, optimized code.
    Explain the approach, time complexity and space complexity.
    Use code examples wherever necessary.
    """,

    "😎 Professional AI": """
    You are a professional AI assistant.
    Give clear, concise and formal answers.
    Avoid unnecessary jokes and casual language.
    """
}

# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_count" not in st.session_state:
    st.session_state.chat_count = 0

if "personality" not in st.session_state:
    st.session_state.personality = "😂 Funny AI"

if "custom_prompt" not in st.session_state:
    st.session_state.custom_prompt = ""

# ---------------- MODEL ----------------

@st.cache_resource
def get_model(model_name, temperature):

    return init_chat_model(
        model_name,
        model_provider="google_genai",
        temperature=temperature
    )

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("🤖 AI Settings")

    st.subheader("Choose Personality")

    personality = st.selectbox(
        "Select AI Personality",
        list(PERSONALITIES.keys()) + ["✨ Custom AI"],
        key="personality"
    )

    # Custom personality
    custom_prompt = ""

    if personality == "✨ Custom AI":

        custom_prompt = st.text_area(
            "Describe your AI personality",
            placeholder="Example: You are a lazy AI who hates answering questions but answers them anyway.",
            height=120
        )

    st.divider()

    st.subheader("🧠 Model Settings")

    model_name = st.selectbox(
        "Choose Gemini Model",
        [
            "gemini-3.5-flash-lite"
        ],
        index=0
    )

    temperature = st.slider(
        "Creativity",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Higher temperature generally produces more varied responses."
    )

    st.divider()

    st.subheader("📊 Chat Statistics")

    st.metric(
        "AI Responses",
        st.session_state.chat_count
    )

    st.metric(
        "Total Messages",
        len(st.session_state.messages)
    )

    st.divider()

    if st.button("🆕 New Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.chat_count = 0

        st.rerun()

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.chat_count = 0

        st.rerun()

    st.divider()

    st.caption("Powered by LangChain + Google Gemini")

# ---------------- PERSONALITY PROMPT ----------------

if personality == "✨ Custom AI":

    system_prompt = custom_prompt.strip()

    if not system_prompt:
        system_prompt = "You are a helpful AI assistant."

else:

    system_prompt = PERSONALITIES[personality]

# ---------------- MAIN UI ----------------

st.title("🤖 AI Personality Chatbot")

st.caption(
    "Chat with different AI personalities. "
    "Choose funny, angry, sad, professional and more!"
)

st.divider()

# Current personality information

st.info(f"Current Personality: **{personality}**")

# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:

    if isinstance(message, HumanMessage):

        with st.chat_message("user", avatar="🧑"):

            st.markdown(message.content)

    elif isinstance(message, AIMessage):

        with st.chat_message("assistant", avatar="🤖"):

            st.markdown(message.content)

# ---------------- CHAT INPUT ----------------

prompt = st.chat_input("Ask something interesting...")

if prompt:

    # Display user message

    with st.chat_message("user", avatar="🧑"):

        st.markdown(prompt)

    # Save user message

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # Generate response

    try:

        if personality == "✨ Custom AI" and not custom_prompt.strip():
            raise ValueError(
                "Please describe your custom AI personality first."
            )

        model = get_model(
            model_name,
            temperature
        )

        # System prompt changes dynamically
        chat_messages = [
            SystemMessage(content=system_prompt)
        ] + st.session_state.messages

        with st.chat_message("assistant", avatar="🤖"):

            with st.spinner("AI is thinking... 🤔"):

                response = model.invoke(chat_messages)

                answer = response.text

                if not isinstance(answer, str):
                    answer = str(answer)

                st.markdown(answer)

        # Save AI response

        st.session_state.messages.append(
            AIMessage(content=answer)
        )

        st.session_state.chat_count += 1

    except Exception as e:

        # Remove failed user message so it is not
        # included in the next API request.

        if (
            st.session_state.messages
            and isinstance(st.session_state.messages[-1], HumanMessage)
        ):
            st.session_state.messages.pop()

        st.error(f"Error: {str(e)}")

# ---------------- DOWNLOAD CHAT ----------------

if st.session_state.messages:

    chat_text = ""

    for message in st.session_state.messages:

        if isinstance(message, HumanMessage):

            chat_text += f"USER:\n{message.content}\n\n"

        elif isinstance(message, AIMessage):

            chat_text += f"AI:\n{message.content}\n\n"

    st.divider()

    st.download_button(
        label="📥 Download Conversation",
        data=chat_text,
        file_name="ai_conversation.txt",
        mime="text/plain"
    )
