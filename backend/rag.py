import uuid
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chat_models import ChatOpenAI
from store import documents_store

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def process_document(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50    
    )
    chunks = splitter.split_text(text)

    vector_store = FAISS.from_texts(chunks, embedding_model)

    doc_id = str(uuid.uuid4())

    documents_store[doc_id] = {
        "vectorstore": vector_store,
        "chunks": chunks
    }

    return doc_id, len(chunks)


def answer_question(doc_id, question):
    if doc_id not in documents_store:
        return None, None

    vector_store = documents_store[doc_id]["vectorstore"]
    chunks = documents_store[doc_id]["chunks"]

    docs = vector_store.similarity_search(question, k=3)

    context = "\n".join([doc.page_content for doc in docs])

    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0
    )

    prompt = f"""
You must answer ONLY from the provided context.
If the answer is not present, say: "Answer not found in document."

Context:
{context}

Question:
{question}
"""

    response = llm.predict(prompt)

    sources = []
    for doc in docs:
        idx = chunks.index(doc.page_content)
        sources.append(idx)

    return response, sources