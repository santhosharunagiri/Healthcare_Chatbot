
import os
import hashlib
from io import BytesIO
from pathlib import Path

import streamlit as st
import chromadb

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MediCare AI Health Assistant",
    page_icon="🏥",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        120deg,
        #080b20,
        #10163c,
        #171b50
    );
    color: white;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: white !important;
}

p, label {
    color: #c5cbe0;
}

.hero-title {
    font-size: 43px;
    font-weight: 800;
    line-height: 1.2;
    color: white;
}

.hero-subtitle {
    font-size: 17px;
    color: #c5cbe0;
    line-height: 1.7;
}

.brand {
    font-size: 30px;
    font-weight: bold;
    color: #8c73ff;
}

.feature-card {
    background: #151b3b;
    border: 1px solid #303967;
    border-radius: 14px;
    padding: 18px;
    min-height: 120px;
    margin-bottom: 12px;
}

.feature-card h4 {
    color: #ffffff;
    margin-bottom: 8px;
}

.feature-card p {
    color: #b7c1df;
    font-size: 14px;
}

.stButton button {
    background: linear-gradient(
        90deg,
        #794bff,
        #258bff
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
}

.stChatInput textarea {
    background: #151b3b !important;
    color: white !important;
}

[data-testid="stChatMessage"] {
    background: #151b3b;
    border: 1px solid #303967;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stFileUploader"] {
    background: #151b3b;
    border: 1px dashed #6c68ff;
    border-radius: 12px;
    padding: 12px;
}

hr {
    border-color: #303967;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HEADER AND HERO SECTION
# ==========================================

st.markdown("""
<div class="brand">
    ✚ MediCare
    <span style="font-size:12px;color:#c5cbe0;">
        Smart Health. Anytime. Anywhere.
    </span>
</div>
""", unsafe_allow_html=True)

st.write("")

left_col, right_col = st.columns(
    [1.15, 0.85],
    gap="large"
)

with left_col:

    st.markdown("""
    <div class="hero-title">
        Your Personal<br>
        AI Health Assistant
    </div>

    <div class="hero-subtitle">
        Get reliable hospital information,
        understand your health reports and
        receive AI-powered assistance instantly.
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class="feature-card">
        <h4>🩺 AI Doctor Consultation</h4>
        <p>Ask healthcare-related questions and get
        AI-powered information.</p>
    </div>

    <div class="feature-card">
        <h4>📄 Upload Medical Reports</h4>
        <p>Upload PDF reports and ask questions
        about their contents.</p>
    </div>

    <div class="feature-card">
        <h4>🌐 Multi-Language Support</h4>
        <p>Ask questions in your preferred language.</p>
    </div>

    <div class="feature-card">
        <h4>🔒 Private & Secure</h4>
        <p>Your health information matters.</p>
    </div>
    """, unsafe_allow_html=True)


with right_col:

    st.image(
        "https://images.unsplash.com/photo-1559839734-2b71ea197ec2?w=700",
        use_container_width=True
    )

    st.markdown("""
    <div style="
        background:#151b3b;
        padding:15px;
        border-radius:12px;
        text-align:center;
        border:1px solid #303967;
    ">
        <h4 style="color:white;">
            Your Health, Our Priority
        </h4>
        <p>AI-powered healthcare assistance</p>
    </div>
    """, unsafe_allow_html=True)


st.divider()


# ==========================================
# 4. PDF UPLOAD SECTION
# ==========================================

st.markdown("## 📄 Upload Your Medical Report")

uploaded_report = st.file_uploader(
    "Choose your medical PDF file",
    type=["pdf"],
    key="medical_report"
)


# ==========================================
# 5. RAG CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"


@st.cache_resource
def load_rag():

    documents = []

    # Read existing hospital PDFs

    for file in DATA_DIR.glob("*.pdf"):

        reader = PdfReader(str(file))

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text()

            if text and text.strip():

                documents.append({
                    "source": file.name,
                    "page": page_number + 1,
                    "content": text
                })

    if not documents:
        raise ValueError(
            "No readable PDF documents found in data folder."
        )

    # Text splitting

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for doc in documents:

        split_texts = splitter.split_text(
            doc["content"]
        )

        for text in split_texts:

            chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "content": text
            })

    # Embedding model

    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # ChromaDB

    client = chromadb.PersistentClient(
        path=str(BASE_DIR / ".chroma_db")
    )

    collection = client.get_or_create_collection(
        name="healthcare_documents"
    )

    # Store original documents

    if collection.count() == 0:

        texts = [
            chunk["content"]
            for chunk in chunks
        ]

        embeddings = embedding_model.encode(
            texts,
            show_progress_bar=False
        )

        collection.add(
            ids=[
                f"doc_{i}"
                for i in range(len(chunks))
            ],
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=[
                {
                    "source": chunk["source"],
                    "page": chunk["page"]
                }
                for chunk in chunks
            ]
        )

    return embedding_model, collection


# ==========================================
# 6. GEMINI API CONFIGURATION
# ==========================================

if "GOOGLE_API_KEY" not in st.secrets:

    st.error(
        "Please configure GOOGLE_API_KEY "
        "in Streamlit Secrets."
    )

    st.stop()


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=st.secrets["GOOGLE_API_KEY"],
    temperature=0.2
)


# ==========================================
# 7. INITIALIZE RAG
# ==========================================

try:

    embedding_model, collection = load_rag()

    st.success(
        "Hospital documents loaded successfully!"
    )

except Exception as e:

    st.error(
        f"Document loading error: {e}"
    )

    st.stop()


# ==========================================
# 8. PROCESS UPLOADED PDF
# ==========================================

if uploaded_report is not None:

    file_bytes = uploaded_report.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    try:

        reader = PdfReader(
            BytesIO(file_bytes)
        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        uploaded_chunks = []

        for page_number, page in enumerate(reader.pages):

            text = page.extract_text()

            if text and text.strip():

                split_texts = splitter.split_text(text)

                for chunk in split_texts:

                    uploaded_chunks.append({
                        "content": chunk,
                        "source": uploaded_report.name,
                        "page": page_number + 1
                    })

        if not uploaded_chunks:

            st.error(
                "No readable text found in uploaded PDF."
            )

        else:

            texts = [
                chunk["content"]
                for chunk in uploaded_chunks
            ]

            ids = [
                f"upload_{file_hash}_{i}"
                for i in range(len(texts))
            ]

            # Check whether chunks already exist

            existing = collection.get(
                ids=ids
            )

            existing_ids = set(
                existing["ids"]
            )

            new_indices = [
                i for i, doc_id in enumerate(ids)
                if doc_id not in existing_ids
            ]

            if new_indices:

                new_texts = [
                    texts[i] for i in new_indices
                ]

                new_embeddings = embedding_model.encode(
                    new_texts,
                    show_progress_bar=False
                )

                collection.add(
                    ids=[
                        ids[i] for i in new_indices
                    ],
                    documents=new_texts,
                    embeddings=new_embeddings.tolist(),
                    metadatas=[
                        {
                            "source": uploaded_chunks[i]["source"],
                            "page": uploaded_chunks[i]["page"]
                        }
                        for i in new_indices
                    ]
                )

                st.success(
                    "Medical report added to RAG successfully!"
                )

                st.info(
                    f"New chunks added: {len(new_indices)}"
                )

            else:

                st.success(
                    "This medical report is already indexed!"
                )

    except Exception as e:

        st.error(
            f"PDF processing error: {e}"
        )


st.divider()


# ==========================================
# 9. CHATBOT SECTION
# ==========================================

st.markdown("## 💬 AI Health Assistant")

st.caption(
    "Ask questions about hospital services "
    "and your uploaded medical documents."
)


# Chat history

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )


# User input

user_query = st.chat_input(
    "Ask your healthcare-related question..."
)


# ==========================================
# 10. GEMINI RAG RESPONSE
# ==========================================

if user_query:

    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):

        st.markdown(user_query)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:

                query_embedding = embedding_model.encode(
                    [user_query]
                ).tolist()

                results = collection.query(
                    query_embeddings=query_embedding,
                    n_results=min(
                        3,
                        collection.count()
                    )
                )

                retrieved_docs = results["documents"][0]

                metadata = results["metadatas"][0]

                context = "\n\n".join(
                    retrieved_docs
                )

                prompt = f"""
You are MediCare, a Healthcare Information Assistant.

Answer the user's question using ONLY the
hospital documents and uploaded medical reports
provided below.

Rules:

1. Do not invent information.
2. Do not provide medical diagnosis.
3. Do not prescribe medicines or treatments.
4. Do not make unsupported medical claims.
5. If the answer is unavailable in the documents,
   clearly say that the information is not available.
6. For emergencies, advise contacting emergency services.
7. Explain answers in a clear and simple way.
8. If the user asks in Tamil, answer in Tamil.
9. If the user asks in English, answer in English.

Hospital and Medical Document Information:

{context}

User Question:

{user_query}

Answer:
"""

                response = llm.invoke(prompt)

                answer = response.content

                if not isinstance(answer, str):
                    answer = str(answer)

                sources = set(
                    f'{item["source"]}, Page {item["page"]}'
                    for item in metadata
                )

                source_text = "\n".join(
                    f"- {source}"
                    for source in sorted(sources)
                )

                final_answer = (
                    f"{answer}\n\n"
                    f"**📚 Sources:**\n{source_text}"
                )

                st.markdown(final_answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": final_answer
                })

            except Exception as e:

                st.error(
                    f"Chatbot error: {e}"
                )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="
    text-align:center;
    padding:20px;
    color:#aab5d5;
">

    <h4 style="color:#8c73ff;">
        ✚ MediCare AI Health Assistant
    </h4>

    <p>
        Smart Health. Anytime. Anywhere.
    </p>

    <p style="font-size:12px;">
        This AI assistant provides information only.
        It does not replace professional medical advice.
    </p>

</div>
""", unsafe_allow_html=True)
