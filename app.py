from dotenv import load_dotenv

# Updated imports
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# Load PDF
loader = PyPDFLoader("Sample.pdf")
docs = loader.load()

# Split text
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=40
)
chunks = splitter.split_documents(docs)

# Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Vector store
vectorstore = FAISS.from_documents(chunks, embeddings)

# Query
query = input("Ask Question: ")
retrieved_docs = vectorstore.similarity_search(query, k=3)

context = "\n".join([doc.page_content for doc in retrieved_docs])

# LLM
llm = ChatGroq(model="llama-3.3-70b-versatile")

prompt = f"""Answer using context.
Context:
{context}
Question:
{query}
"""

response = llm.invoke(prompt)
print(response.content)
