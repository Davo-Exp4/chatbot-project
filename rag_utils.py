import os
import glob
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain



def load_documents(path: str):
    """
    Carga todos los documentos .md de un directorio y sus subdirectorios,
    y les asigna metadatos según su carpeta de origen.

    Args:
        path (str): La ruta a la carpeta principal (ej. "knowledge-base").

    Returns:
        list: Una lista de objetos Document de LangChain.
    """
    print(f"Cargando documentos desde: {path}")
    
    # kwargs para el loader, para manejar diferentes codificaciones de texto
    text_loader_kwargs = {'encoding': 'utf-8'}
    
    documents = []
    # Busca todas las subcarpetas dentro de la ruta principal
    folders = glob.glob(os.path.join(path, "*"))

    for folder in folders:
        if os.path.isdir(folder):
            doc_type = os.path.basename(folder)
            
            # Usamos DirectoryLoader para cargar todos los .md de la carpeta
            loader = DirectoryLoader(
                folder,
                glob="**/*.md",
                loader_cls=TextLoader,
                loader_kwargs=text_loader_kwargs
            )
            folder_docs = loader.load()
            
            # Asignamos la "etiqueta" (metadato) a cada documento
            for doc in folder_docs:
                doc.metadata["doc_type"] = doc_type
                documents.append(doc)
    
    print(f"Se encontraron {len(documents)} documentos.")
    return documents


def split_documents(documents: list):
    """
    Divide una lista de documentos en chunks más pequeños y superpuestos.

    Args:
        documents (list): La lista de documentos cargados.

    Returns:
        list: Una lista de chunks (fragmentos de documentos).
    """
    print("Dividiendo documentos en chunks...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    
    print(f"Se crearon {len(chunks)} chunks.")
    return chunks

def create_vector_store(chunks: list, db_name: str):
    """
    Crea una base de datos de vectores Chroma a partir de una lista de chunks.

    Args:
        chunks (list): La lista de chunks de texto.
        db_name (str): El nombre de la carpeta donde se guardará la base de datos.
    """
    print("Creando la base de datos de vectores...")
    
    # 1. Inicializar el modelo de embeddings de OpenAI
    # Este objeto sabe cómo convertir texto en vectores llamando a la API de OpenAI.
    embeddings = OpenAIEmbeddings()
    
    # 2. Crear el vector store con Chroma
    # Esta es la operación principal. Toma todos los chunks, los convierte
    # en vectores usando el modelo de embeddings, y los guarda en Chroma.
    # `persist_directory` le dice a Chroma que guarde la base de datos en el disco
    # para que no tengamos que reconstruirla cada vez.
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings, 
        persist_directory=db_name
    )
    
    print(f"Base de datos '{db_name}' creada con {vectorstore._collection.count()} documentos.")
    return vectorstore

def create_rag_chain(db_name: str, model_name: str):
    """
    Crea y devuelve una cadena de RAG completa para responder preguntas.

    Args:
        db_name (str): El nombre de la carpeta de la base de datos Chroma.
        model_name (str): El nombre del modelo de OpenAI a usar (ej. "gpt-4o-mini").

    Returns:
        Runnable: Una cadena de LangChain lista para ser invocada.
    """
    print("Configurando la cadena de RAG...")
    
    # 1. Cargar la base de datos de vectores que ya creamos
    embeddings = OpenAIEmbeddings()
    vector_store = Chroma(persist_directory=db_name, embedding_function=embeddings)
    
    # 2. Crear un "Retriever"
    # Un retriever es un componente especializado en buscar y "recuperar"
    # documentos de la base de datos basados en la similitud con una consulta.
    retriever = vector_store.as_retriever()
    
    # 3. Crear una plantilla de prompt
    # Esta plantilla estructura cómo le presentaremos la información al LLM.
    # Le damos el contexto recuperado y la pregunta del usuario.
    template = """
    Responde la pregunta basándote únicamente en el siguiente contexto.
    Si la respuesta no se encuentra en el contexto, di "No tengo información sobre eso".

    Contexto:
    {context}

    Pregunta:
    {question}
    """
    prompt_template = PromptTemplate.from_template(template)
    
    # 4. Inicializar el LLM
    llm = ChatOpenAI(model_name=model_name, temperature=0)
    
    # 5. Crear la cadena de RAG usando el lenguaje de expresión de LangChain (LCEL)
    # Esta es la "receta" que une todos nuestros componentes.
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt_template
        | llm
        | StrOutputParser()
    )
    
    print("¡Cadena de RAG lista!")
    return rag_chain


def create_conversational_chain(db_name: str, model_name: str):
    """
    Crea una cadena de recuperación conversacional con memoria.

    Args:
        db_name (str): El nombre de la carpeta de la base de datos Chroma.
        model_name (str): El nombre del modelo de OpenAI.

    Returns:
        ConversationalRetrievalChain: La cadena de LangChain lista para usar.
    """
    print("Cargando la base de datos de vectores existente...")
    embeddings = OpenAIEmbeddings()
    vector_store = Chroma(persist_directory=db_name, embedding_function=embeddings)
    retriever = vector_store.as_retriever()
    
    print("Configurando la cadena conversacional con memoria...")
    
    # 1. Configurar la memoria
    # ConversationBufferMemory guarda los mensajes y los extrae en una variable.
    memory = ConversationBufferMemory(
        memory_key='chat_history', 
        return_messages=True
    )
    
    # 2. Inicializar el LLM
    llm = ChatOpenAI(model_name=model_name, temperature=0)
    
    # 3. Crear la cadena conversacional
    # Esta cadena especializada sabe cómo tomar una nueva pregunta, combinarla
    # con el historial de chat para crear una pregunta independiente, buscar
    # en el retriever y luego responder.
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory
    )
    
    print("¡Cadena conversacional lista!")
    return chain