
import os
from pathlib import Path
import streamlit as st
import chromadb

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI


# Page Configuration
st.set_page_config(
    page_title="MediCare AI Health Assistant",
    page_icon="🏥",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(
        120deg,
        #080b20,
        #10163c,
        #171b50
    );
    color: white;
}

/* Main Container */
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Heading */
h1 {
    color: #ffffff !important;
    font-size: 42px !important;
    font-weight: 700 !important;
}

/* Paragraph */
p {
    color: #c5cbe0;
}

/* Chat Input */
.stChatInput textarea {
    background-color: #151b3b !important;
    color: white !important;
}

/* Success Message */
.stAlert {
    background-color: #142c39;
    color: white;
    border-radius: 12px;
}

/* Buttons */
.stButton button {
    background: linear-gradient(
        90deg,
        #7148ff,
        #258bff
    );
    color: white;
    border: none;
    border-radius: 10px;
}

/* Chat Message */
[data-testid="stChatMessage"] {
    background-color: #141a38;
    border-radius: 12px;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)

# Application Header
st.markdown("""
<div style="padding:20px 0px 30px 0px;">

    <h1>✚ MediCare</h1>

    <h2 style="color:white; font-size:35px;">
        Your Personal AI Health Assistant
    </h2>

    <p style="font-size:17px;">
        Get reliable hospital information,
        understand your health reports and
        receive AI-powered assistance.
    </p>

</div>
""", unsafe_allow_html=True)


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"


# Main Layout
left_col, right_col = st.columns([1.2, 1])

with left_col:

    st.markdown("""
    <h2 style="color:white;">
        Your Health, Our Priority
    </h2>

    <p style="font-size:17px;">
        Your personal AI healthcare assistant.
        Upload your medical reports and ask
        questions about hospital services.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("### 🩺 AI Doctor Consultation")
    st.write("Get AI-powered hospital information.")

    st.markdown("### 📄 Upload Medical Reports")

    uploaded_report = st.file_uploader(
        "Upload your medical PDF",
        type=["pdf"],
        key="medical_report"
    )

    if uploaded_report is not None:

        st.success(
            f"Uploaded: {uploaded_report.name}"
        )

        st.info(
            "Report uploaded successfully!"
        )

    st.markdown("### 🌐 Multi-Language Support")
    st.write("Ask questions in your preferred language.")

    st.markdown("### 🔒 Private & Secure")
    st.write("Your healthcare information matters.")

with right_col:

    st.image(
        "https://images.unsplash.com/photo-1559839734-2b71ea197ec2?w=700",
        use_container_width=True
    )


# Load documents, embeddings and vector database
@st.cache_resource
def load_rag():

    # Read PDF documents
    documents = []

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
        raise ValueError("No readable PDF documents found.")

    # Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for doc in documents:

        split_texts = splitter.split_text(doc["content"])

        for text in split_texts:

            chunks.append({
                "source": doc["source"],
                "page": doc["page"],
                "content": text
            })

    # Load embedding model
    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # Create ChromaDB
    client = chromadb.PersistentClient(
        path=str(BASE_DIR / ".chroma_db")
    )

    collection = client.get_or_create_collection(
        name="healthcare_documents"
    )

    # Store embeddings if collection is empty
    if collection.count() == 0:

        texts = [chunk["content"] for chunk in chunks]

        embeddings = embedding_model.encode(
            texts,
            show_progress_bar=False
        )

        collection.add(
            ids=[f"doc_{i}" for i in range(len(chunks))],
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


# Load Gemini
if "GOOGLE_API_KEY" not in st.secrets:
    st.error("Please configure GOOGLE_API_KEY in Streamlit Secrets.")
    st.stop()

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=st.secrets["GOOGLE_API_KEY"],
    temperature=0.2
)

# Initialize RAG
try:
    embedding_model, collection = load_rag()
    st.success("Hospital documents loaded successfully!")

except Exception as e:
    st.error(f"Document loading error: {e}")
    st.stop()


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
user_query = st.chat_input("Ask your hospital-related question...")

if user_query:

    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):

        with st.spinner("Searching hospital documents..."):

            query_embedding = embedding_model.encode(
                [user_query]
            ).tolist()

            results = collection.query(
                query_embeddings=query_embedding,
                n_results=min(3, collection.count())
            )

            retrieved_docs = results["documents"][0]
            metadata = results["metadatas"][0]

            context = "\n\n".join(retrieved_docs)

            prompt = f"""
You are a Healthcare Information Assistant.

Answer using ONLY the hospital information below.

Rules:
1. Do not invent information.
2. Do not provide medical diagnosis.
3. Do not prescribe medicines or treatments.
4. If information is unavailable, say so clearly.
5. For emergencies, advise contacting emergency services.

Hospital Information:
{context}

User Question:
{user_query}

Answer:
"""

            response = llm.invoke(prompt)

            answer = response.content

            sources = set(
                f'{item["source"]}, Page {item["page"]}'
                for item in metadata
            )

            source_text = "\n".join(
                f"- {source}" for source in sorted(sources)
            )

            final_answer = (
                f"{answer}\n\n**Sources:**\n{source_text}"
            )

            st.markdown(final_answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": final_answer
    })
