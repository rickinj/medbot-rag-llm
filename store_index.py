from dotenv import load_dotenv
import os
from src.helper import (
    load_pdf_files,
    filter_to_minimal_docs,
    text_split,
    download_embeddings
)
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

# Load environment variables

try:
    load_dotenv()
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY not found in .env")

    os.environ['PINECONE_API_KEY'] = PINECONE_API_KEY
    print("Environment variables loaded")

except Exception as e:
    print(f"Error loading environment variables: {e}")
    exit()

# Step 1: Load PDFs

try:
    print("Loading PDFs...")
    extracted_data = load_pdf_files(data='data/')

    if not extracted_data:
        raise ValueError("No PDFs loaded")

    print(f"Loaded {len(extracted_data)} documents")

except Exception as e:
    print(f"Error in PDF loading: {e}")
    exit()

# Step 2: Filter Data

try:
    print("Filtering documents...")
    filtered_data = filter_to_minimal_docs(extracted_data)

    if not filtered_data:
        raise ValueError("Filtering returned empty data")

    print(f"Filtered documents: {len(filtered_data)}")

except Exception as e:
    print(f"Error in filtering: {e}")
    exit()

# Step 3: Text Splitting

try:
    print("Splitting text into chunks...")
    text_chunks = text_split(filtered_data)

    if not text_chunks:
        raise ValueError("Text splitting failed")

    print(f"Created {len(text_chunks)} chunks")

except Exception as e:
    print(f"Error in text splitting: {e}")
    exit()

# Step 4: Embeddings

try:
    print("Loading embeddings...")
    embedding = download_embeddings()
    print("✅ Embeddings ready")

except Exception as e:
    print(f"Error loading embeddings: {e}")
    exit()

# Step 5: Pinecone Setup

try:
    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=PINECONE_API_KEY)

    index_name = "medical-chatbot"

    if not pc.has_index(index_name):
        print("Creating Pinecone index...")
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
        print("Index created")

    else:
        print("Index already exists")

    index = pc.Index(index_name)

except Exception as e:
    print(f"Error setting up Pinecone: {e}")
    exit()

# Step 6: Store in Vector DB

try:
    print("Storing documents in Pinecone...")
    docsearch = PineconeVectorStore.from_documents(
        documents=text_chunks,
        embedding=embedding,
        index_name=index_name
    )
    print("Documents stored successfully")

except Exception as e:
    print(f"Error storing documents: {e}")
    exit()


# DONE
print("Pipeline completed successfully!")