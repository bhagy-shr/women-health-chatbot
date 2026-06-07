import os
import streamlit as st # type: ignore
from sentence_transformers import SentenceTransformer # type: ignore
from pinecone import Pinecone # type: ignore
from groq import Groq # type: ignore
from dotenv import load_dotenv # type: ignore

load_dotenv()

st.set_page_config(
    page_title="Women's Health Assistant",
    page_icon="🤍",
    layout="centered"
)

st.markdown("""
    <style>
    /* Main background */
    .main { background-color: #fff8f5; }
    
    /* App container */
    .block-container { padding-top: 2rem; max-width: 750px; }
    
    /* Welcome card */
    .welcome-card {
        background: linear-gradient(135deg, #ff9a8b, #ff6b9d);
        border-radius: 16px;
        padding: 24px 28px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 4px 15px rgba(255, 107, 157, 0.3);
    }
    .welcome-card h2 {
        margin: 0 0 8px 0;
        font-size: 22px;
        font-weight: 700;
    }
    .welcome-card p {
        margin: 0;
        font-size: 15px;
        opacity: 0.95;
        line-height: 1.5;
    }

    /* Suggested questions */
    .suggest-label {
        font-size: 13px;
        color: #b5604a;
        font-weight: 600;
        margin-bottom: 8px;
        margin-top: 4px;
    }

    /* Disclaimer */
    .disclaimer {
        background-color: #fff3e0;
        border-left: 4px solid #ff9800;
        padding: 10px 14px;
        border-radius: 6px;
        font-size: 12.5px;
        color: #7a4f00;
        margin-bottom: 20px;
        line-height: 1.5;
    }

    /* Source expander styling */
    .source-item {
        background: #fff0eb;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 8px;
        border-left: 3px solid #ff6b6b;
        font-size: 13px;
    }

    /* Chat input */
    .stChatInput > div { border-radius: 24px; }

    /* Clear button */
    .stButton > button {
        border-radius: 20px;
        border: 1px solid #ffb3a0;
        color: #c0392b;
        background: white;
        font-size: 13px;
        padding: 4px 16px;
    }
    .stButton > button:hover {
        background: #fff0eb;
        border-color: #ff6b6b;
    }
    </style>
""", unsafe_allow_html=True)


# ── Load models (cached) ──────────────────────────────────────────────
@st.cache_resource
def load_models():
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
    index = pc.Index("womens-health-512")
    groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return embedding_model, index, groq_client

embedding_model, index, groq_client = load_models()


# ── Session state ─────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Header ────────────────────────────────────────────────────────────
st.markdown("""
<div class="welcome-card">
    <h2>🌸 Women's Health Assistant</h2>
    <p>This is a safe, private space to ask anything about your health —
    periods, discharge, PCOS, PMS, or puberty. No question is too small 
    or too embarrassing. I'm here for you. 💛</p>
</div>
""", unsafe_allow_html=True)

# Disclaimer
st.markdown("""
<div class="disclaimer">
    ⚠️ <b>For information only.</b> This assistant shares general health 
    information from verified sources. It is not a substitute for professional 
    medical advice. Please consult a doctor for personal health concerns.
</div>
""", unsafe_allow_html=True)


# ── Suggested questions (only show when chat is empty) ────────────────
SUGGESTED = [
    "What are the phases of the menstrual cycle?",
    "What does vaginal discharge color mean?",
    "What are symptoms of PCOS?",
    "When will I get my first period?",
    "What causes PMS and how can I manage it?",
]

if not st.session_state.messages:
    st.markdown('<div class="suggest-label">💬 Not sure where to start? Try asking:</div>', 
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, suggestion in enumerate(SUGGESTED):
        with cols[i % 2]:
            if st.button(suggestion, key=f"suggest_{i}"):
                st.session_state.pending_question = suggestion
                st.rerun()


# ── Display chat history ──────────────────────────────────────────────
for message in st.session_state.messages:
    avatar = "💙" if message["role"] == "assistant" else "❓"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])


# ── Clear chat button (only show when there are messages) ─────────────

if st.button("🗑️ Clear conversation"):
    st.session_state.messages = []
    st.rerun()


# ── Handle question (from input or suggested button) ──────────────────
question = None

if "pending_question" in st.session_state:
    question = st.session_state.pending_question
    del st.session_state.pending_question

typed = st.chat_input("How may I help you today?")
if typed:
    question = typed

if question:
    # Show user message
    with st.chat_message("user", avatar="❓"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    # Retrieve from Pinecone
    with st.spinner("Looking through health resources..."):
        query_vector = embedding_model.encode(question).tolist()
        results = index.query(
            vector=query_vector,
            top_k=3,
            include_metadata=True
        )
        context_chunks = [m["metadata"]["text"] for m in results["matches"]]
        context = "\n\n---\n\n".join(context_chunks)

    # Build prompts
    system_prompt = """You are a warm, compassionate women's health assistant. 
You speak in a friendly, non-judgmental, and easy-to-understand way.
Answer questions based ONLY on the provided context from verified health sources.
If the context doesn't have enough information, say so honestly and kindly.
Always remind users to consult a healthcare provider for personal medical concerns.
Never make the user feel embarrassed for asking any question."""

    user_prompt = f"""Context from verified health articles:
{context}

User question: {question}

Answer warmly and clearly based only on the context above."""

    # Call Groq
    with st.spinner("Preparing your answer..."):
        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=500,
            temperature=0.3
        )
        answer = response.choices[0].message.content

    # Show answer
    with st.chat_message("assistant", avatar="💙"):
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

    # Show sources
    with st.expander("📚 Health sources used for this answer"):
        for i, match in enumerate(results["matches"]):
            source = match["metadata"]["source"].replace(".md", "").replace("_", " ").title()
            score = round(match["score"], 4)
            preview = match["metadata"]["text"][:180].strip()
            st.markdown(f"""
<div class="source-item">
    <b>{i+1}. {source}</b> &nbsp;|&nbsp; relevance score: {score}<br>
    <span style="color:#666;">{preview}...</span>
</div>
""", unsafe_allow_html=True)