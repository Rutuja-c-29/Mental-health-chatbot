import logging
import os
import re
from typing import List, Dict

import streamlit as st

logger = logging.getLogger(__name__)

try:
    from google import genai
except ImportError as exc:
    raise ImportError("google-genai is required. Install dependencies with 'pip install -r requirements.txt'.") from exc


DEFAULT_MODEL_NAME = "gemini-2.5-flash"

MENTAL_HEALTH_KEYWORDS = {
    "mental", "depress", "anxiety", "stress", "therapy", "therapist", "counsel", "panic",
    "mindfulness", "wellbeing", "well-being", "trauma", "coping", "self-care", "self care",
    "burnout", "emotion", "feel", "sleep", "insomnia", "relationship", "mental health",
    "support", "mood", "sad", "hopeless", "anger", "fear", "worry", "suicide", "suicidal",
    "psych", "lonely", "isolation"
}

OUT_OF_SCOPE_MESSAGE = (
    "I’m here to discuss mental health, emotional wellbeing, and related topics only. "
    "Please ask a question within that area so I can help."
)

SYSTEM_INSTRUCTION = (
    "You are a compassionate and supportive mental health assistant. "
    "Your role is to provide evidence-based, empathetic guidance on mental health, emotional wellbeing, "
    "stress management, relationships, self-care, and related topics. "
    "Always remind users that you are not a licensed professional and encourage them to seek "
    "professional help for crises, diagnoses, or serious concerns. "
    "If a user asks about something completely unrelated to mental health or wellbeing "
    "(like cooking, sports, technology unrelated to wellbeing, etc.), politely explain that you "
    "specialize in mental health support and gently redirect them back to that focus. "
    "Be flexible and understanding—users may not always use exact mental health terminology, "
    "so interpret their intent and provide helpful guidance within your scope."
)

TIPS = [
    "I’m an AI, not a substitute for professional mental health care.",
    "If you’re in immediate danger or thinking about harming yourself, call emergency services or a crisis line right away.",
    "I can share coping strategies, grounding exercises, and general education about mental health."
]


@st.cache_resource(show_spinner=False)
def get_client() -> genai.Client:
    """Initialise the Gemini client once per session."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Set GEMINI_API_KEY (preferred) or GOOGLE_API_KEY before launching the app. "
            "Visit https://ai.google.dev/ to create an API key."
        )

    return genai.Client(api_key=api_key)


def get_model_name() -> str:
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL_NAME)


def normalise_text(text: str) -> str:
    """Collapse whitespace and lowercase to help with keyword detection."""
    return re.sub(r"\s+", " ", text.strip().lower())


def is_in_scope(user_text: str) -> bool:
    """Simple heuristic filter to ensure the question relates to mental health."""
    normalised = normalise_text(user_text)
    if not normalised:
        return False

    keyword_hits = [kw for kw in MENTAL_HEALTH_KEYWORDS if kw in normalised]
    return len(keyword_hits) > 0


def generate_response(client: genai.Client, history: List[Dict[str, str]], user_message: str) -> str:
    """Call Gemini with the conversational history."""
    formatted_history = []
    
    # Prepend system instruction as first user-model exchange
    formatted_history.append({
        "role": "user",
        "parts": [{"text": SYSTEM_INSTRUCTION}],
    })
    formatted_history.append({
        "role": "model",
        "parts": [{"text": "Understood. I'll provide compassionate, evidence-based mental health guidance."}],
    })
    
    for message in history:
        # Map "assistant" to "model" for Gemini API
        role = "model" if message["role"] == "assistant" else message["role"]
        formatted_history.append({
            "role": role,
            "parts": [{"text": message["content"]}],
        })

    formatted_history.append({"role": "user", "parts": [{"text": user_message}]})

    try:
        response = client.models.generate_content(
            model=get_model_name(),
            contents=formatted_history,
        )
    except Exception as exc:  # pragma: no cover - network/API errors handled at runtime
        logger.exception("Gemini API request failed")
        return (
            "I ran into a problem reaching the Gemini service. Please check your internet connection, "
            "API key, and configured model, then try again. "
            f"(Technical details: {exc})"
        )

    return response.text.strip() if response.text else "I’m sorry, I don’t have a response right now."


def initialize_session_state():
    if "conversations" not in st.session_state:
        st.session_state.conversations = []
    
    if "current_conversation_id" not in st.session_state:
        st.session_state.current_conversation_id = None
    
    if "chat_history" not in st.session_state:
        # Start with empty chat history - no welcome message
        st.session_state.chat_history = []


def create_new_chat():
    """Start a new conversation."""
    # Save current conversation if it has messages
    if len(st.session_state.chat_history) > 0:
        conversation_title = get_conversation_title(st.session_state.chat_history)
        st.session_state.conversations.append({
            "id": st.session_state.current_conversation_id or len(st.session_state.conversations),
            "title": conversation_title,
            "history": st.session_state.chat_history.copy()
        })
    
    # Reset to new conversation with empty history
    st.session_state.current_conversation_id = len(st.session_state.conversations)
    st.session_state.chat_history = []


def get_conversation_title(history: List[Dict[str, str]]) -> str:
    """Generate a contextual title using AI based on the conversation."""
    # Collect first few user messages for context
    user_messages = []
    for msg in history:
        if msg["role"] == "user":
            user_messages.append(msg["content"])
            if len(user_messages) >= 3:  # Use first 3 messages for context
                break
    
    if not user_messages:
        return "New conversation"
    
    # Use Gemini to generate a short, contextual title
    try:
        client = get_client()
        conversation_summary = "\n".join(user_messages[:3])
        
        prompt = f"""Based on this conversation about mental health, generate a very short title (3-5 words max) that captures the main topic. 
        
Conversation:
{conversation_summary}

Reply with ONLY the title, no quotes, no explanation. Examples: "Anxiety at work", "Sleep problems", "Relationship stress", "Coping with grief"""
        
        response = client.models.generate_content(
            model=get_model_name(),
            contents=[{"role": "user", "parts": [{"text": prompt}]}],
        )
        
        title = response.text.strip().strip('"').strip("'")
        # Limit to reasonable length
        if len(title) > 40:
            title = title[:40] + "..."
        return title if title else user_messages[0][:50]
        
    except Exception as e:
        # Fallback to first user message if AI title generation fails
        logger.warning(f"Failed to generate AI title: {e}")
        title = user_messages[0][:50]
        return title + "..." if len(user_messages[0]) > 50 else title


def load_conversation(conversation_id: int):
    """Load a previous conversation."""
    for conv in st.session_state.conversations:
        if conv["id"] == conversation_id:
            st.session_state.current_conversation_id = conversation_id
            st.session_state.chat_history = conv["history"].copy()
            break


def render_sidebar():
    with st.sidebar:
        # Logo/Title at top
        st.markdown("### 🧠 Mental Health Bot")
        
        # New Chat button
        if st.button("➕ New chat", use_container_width=True, type="primary"):
            create_new_chat()
            st.rerun()
        
        st.markdown("")  # spacing
        
        # Recent Conversations section
        if st.session_state.conversations:
            st.markdown("##### Chats")
            # Show most recent first
            for conv in reversed(st.session_state.conversations):
                is_current = conv["id"] == st.session_state.current_conversation_id
                # Use container with styling similar to ChatGPT
                if st.button(
                    conv['title'], 
                    key=f"conv_{conv['id']}", 
                    use_container_width=True,
                    disabled=is_current,
                    help=conv['title']
                ):
                    load_conversation(conv["id"])
                    st.rerun()
        
        # Push footer to bottom with spacer
        st.markdown("<div style='flex-grow: 1;'></div>", unsafe_allow_html=True)
        
        # Footer section at bottom
        st.markdown("---")
        with st.expander("ℹ️ Important Information"):
            st.markdown("**Tips for using this app:**")
            for tip in TIPS:
                st.markdown(f"- {tip}")
            st.markdown("")
            st.markdown(
                "**Need urgent help?** Contact emergency services or a crisis hotline: "
                "[988 Lifeline](https://988lifeline.org/) | [Find a helpline](https://findahelpline.com/)"
            )


def main():
    st.set_page_config(
        page_title="Mental Health Chatbot", 
        page_icon="🧠", 
        layout="wide",
        initial_sidebar_state="expanded"
    )

    initialize_session_state()
    render_sidebar()
    
    # Center content with ChatGPT-like styling
    st.markdown("""
        <style>
        /* Hide Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        
        /* Force black background everywhere */
        * {
            background-color: #000000 !important;
        }
        
        .stApp, .main, .block-container, section, div {
            background-color: #000000 !important;
        }
        
        /* Center chat container */
        .block-container {
            max-width: 48rem;
            padding-top: 2rem;
        }
        
        /* Chat message styling */
        .stChatMessage {
            padding: 1rem !important;
            border-radius: 0.75rem !important;
            margin-bottom: 1rem !important;
            background-color: #1a1a1a !important;
        }
        
        /* User messages */
        .stChatMessage[data-testid*="user"] {
            background-color: #2d2d2d !important;
        }
        
        .stChatMessage[data-testid*="user"] * {
            background-color: #2d2d2d !important;
        }
        
        /* Assistant messages */
        .stChatMessage[data-testid*="assistant"] {
            background-color: #1a1a1a !important;
        }
        
        .stChatMessage[data-testid*="assistant"] * {
            background-color: #1a1a1a !important;
        }
        
        /* Message text - force white */
        .stChatMessage p, .stChatMessage span, .stChatMessage div {
            color: #ffffff !important;
            line-height: 1.6;
        }
        
        /* Input box styling - force black/dark */
        .stChatInputContainer, .stChatInputContainer * {
            background-color: #1a1a1a !important;
        }
        
        .stChatInputContainer input, 
        .stChatInputContainer textarea {
            background-color: #2d2d2d !important;
            color: #ffffff !important;
            border: 1px solid #404040 !important;
            border-radius: 1.5rem !important;
        }
        
        /* Force all input elements dark */
        input, textarea, [contenteditable="true"] {
            background-color: #2d2d2d !important;
            color: #ffffff !important;
        }
        
        /* Sidebar - very dark */
        [data-testid="stSidebar"], 
        [data-testid="stSidebar"] * {
            background-color: #0a0a0a !important;
        }
        
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
            color: #ffffff !important;
        }
        
        /* Buttons */
        .stButton button {
            text-align: left !important;
            padding: 0.5rem 0.75rem !important;
            border-radius: 0.5rem !important;
            background-color: transparent !important;
            color: #ffffff !important;
            border: none !important;
        }
        
        .stButton button:hover {
            background-color: #2d2d2d !important;
        }
        
        .stButton button:disabled {
            background-color: #2d2d2d !important;
        }
        
        .stButton button[kind="primary"] {
            background-color: #10a37f !important;
        }
        
        .stButton button[kind="primary"]:hover {
            background-color: #0d8f6f !important;
        }
        
        /* All text white */
        h1, h2, h3, h4, h5, h6, p, span, div, label, li {
            color: #ffffff !important;
        }
        
        /* Expander */
        .streamlit-expanderHeader, 
        .streamlit-expanderContent,
        .streamlit-expanderHeader *,
        .streamlit-expanderContent * {
            background-color: #1a1a1a !important;
            color: #ffffff !important;
        }
        
        /* Spinner */
        .stSpinner > div {
            border-top-color: #10a37f !important;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Show welcome screen if no messages yet
    if len(st.session_state.chat_history) == 0:
        st.markdown("""
            <div style='text-align: center; padding: 4rem 2rem; background-color: #000000 !important;'>
                <h1 style='font-size: 2.5rem; font-weight: 400; margin-bottom: 1rem; color: #ffffff !important; background-color: transparent !important;'>
                    Ready when you are.
                </h1>
            </div>
        """, unsafe_allow_html=True)
    else:
        # Display chat messages only if conversation has started
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    user_prompt = st.chat_input("Ask anything about mental health, wellbeing, or emotional support...")

    if user_prompt:
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})

        client = get_client()
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                reply = generate_response(client, st.session_state.chat_history[:-1], user_prompt)
                st.markdown(reply)

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        
        # Auto-save conversation after each exchange
        if st.session_state.current_conversation_id is not None:
            # Update existing conversation
            for conv in st.session_state.conversations:
                if conv["id"] == st.session_state.current_conversation_id:
                    conv["history"] = st.session_state.chat_history.copy()
                    conv["title"] = get_conversation_title(st.session_state.chat_history)
                    break
        
        st.rerun()


if __name__ == "__main__":
    main()
