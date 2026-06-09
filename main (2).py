#gemini api
import os

GOOGLE_API_KEY="AQ.Ab8RN6K3LJRNS-to6Gwa1qLLDR9BDBRe5C8z8_32mUdicrTS3w"

os.environ["GOOGLE_API_KEY"]=GOOGLE_API_KEY

#upload pdf
from google.colab import files

uploaded = files.upload()


#read pdf
from langchain_community.document_loaders import PyPDFLoader

# Loader ko file path dein
loader = PyPDFLoader("abc_technologies_employee_handbook-v2.pdf")

# Documents load karein
documents = loader.load()

# Test karne ke liye check karein ke data load hua ya nahi
print(f"Total pages loaded: {len(documents)}")
print(documents[0].page_content[:500])  # Pehle page ka thora sa text print karega


#split into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Splitter initialize karein
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

# Documents ko chunks me split karein
docs = splitter.split_documents(documents)

# Verification ke liye check karein ke kitne chunks bane
print(f"Total chunks created: {len(docs)}")
print(f"First chunk content:\n{docs[0].page_content}")


#create vector database
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Ek chota aur bohot hi behtareen open-source model
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_db = FAISS.from_documents(docs, embeddings)
print("Vector database ready using HuggingFace!")

#Create Retriever
retriever = vector_db.as_retriever(
    search_kwargs={"k":3}
)

#Create Gemini LLM
from langchain_google_genai import ChatGoogleGenerativeAI

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.3
)

# 1.Ask Question
query = "What is the work from home policy?"

#Retrieve relevant chunks
similar_docs = vector_db.similarity_search(query, k=2)

# 2.Create Prompt
context = "\n".join(
    [doc.page_content for doc in similar_docs]
)

# 3. prompt template 
prompt = f"""
Answer using only the provided context.

Context:
{context}

Question:
{query}
"""

# 4. Final prompt 
print("--- Prompt Successfully Created ---")
print(prompt)

response = llm.invoke(prompt)

print(response.content)
