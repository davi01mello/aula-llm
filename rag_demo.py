from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import os

load_dotenv()

#  Carrega o documento
print("\n Carregando documento...")
loader = TextLoader("documento.txt", encoding="utf-8")
docs = loader.load()

#Divide em chunks 
print("  Dividindo em chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50,
)
chunks = splitter.split_documents(docs)
print(f"   → {len(chunks)} chunks criados")

# Gera embeddings e monta banco vetorial 
print("Gerando embeddings com Gemini...")
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
banco_vetorial = FAISS.from_documents(chunks, embeddings)
print("   → Banco vetorial pronto (FAISS local)")

# Configura o LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0,
)

# Prompt que força o modelo a usar só o doc 
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="""
Você é um assistente que responde perguntas com base EXCLUSIVAMENTE no documento fornecido.
Se a resposta não estiver no documento, diga: "Essa informação não está no documento."
Nunca invente ou use conhecimento externo.

Documento:
{context}

Pergunta: {question}
Resposta:"""
)

#  Monta a chain moderna 
retriever = banco_vetorial.as_retriever(search_kwargs={"k": 3})

def formatar_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | formatar_docs, "question": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)

# Loop de perguntas ao vivo
print("\n" + "="*60)
print("  RAG pronto! Faça perguntas sobre o documento.")
print("  Digite 'sair' para encerrar.")
print("="*60)

while True:
    pergunta = input("\n Sua pergunta: ").strip()
    if pergunta.lower() == "sair":
        print("Encerrando. Até mais!\n")
        break

    print("\nBuscando chunks relevantes...")
    chunks_usados = retriever.invoke(pergunta)
    print(f" Chunks usados como contexto:")
    for i, doc in enumerate(chunks_usados, 1):
        print(f"   [{i}] {doc.page_content[:120]}...")

    print("\n Resposta:")
    resposta = rag_chain.invoke(pergunta)
    print(resposta)