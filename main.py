import os
from dotenv import load_dotenv
import rag_utils
import gradio as gr

def setup():
    """
    Realiza la configuración inicial: carga de claves y creación del vector store si no existe.
    """
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("La clave OPENAI_API_KEY no fue encontrada en el archivo .env")

    db_name = "vector_db"
    
    # Si la base de datos no existe, la creamos por única vez.
    if not os.path.exists(db_name):
        print("La base de datos de vectores no existe. Creándola ahora...")
        documents = rag_utils.load_documents("knowledge-base")
        chunks = rag_utils.split_documents(documents)
        rag_utils.create_vector_store(chunks, db_name)
    else:
        print("La base de datos de vectores ya existe. Cargando...")

# --- LÓGICA PRINCIPAL DE LA APLICACIÓN ---

def main():
    """
    Función principal que configura la cadena de RAG y lanza la interfaz de Gradio.
    """
    # 1. Realizar la configuración inicial
    setup()
    
    # 2. Definir constantes y crear la cadena conversacional
    model_name = "gpt-4o-mini"
    db_name = "vector_db"
    conversation_chain = rag_utils.create_conversational_chain(db_name, model_name)
    
    print("\n--- ¡Lanzando la Interfaz de Chat de Insurellm! ---")

    # 3. Definir la función que Gradio llamará para cada mensaje del usuario
    def chat(message, history):
        """
        Función de respuesta para la interfaz de Gradio.
        
        Nota importante: El parámetro 'history' es gestionado por Gradio para la UI,
        pero nuestra lógica de memoria real está encapsulada dentro de 'conversation_chain'.
        No necesitamos pasarle el historial manualmente.
        """
        # Invocamos la cadena con la pregunta del usuario.
        # La cadena gestiona automáticamente el historial de conversación.
        result = conversation_chain.invoke({"question": message})
        return result["answer"]

    # 4. Crear y lanzar la interfaz de Gradio
    chat_interface = gr.ChatInterface(
        fn=chat,
        title="🤖 Asistente de Conocimiento de Insurellm",
        description="Haz preguntas sobre los documentos internos de la empresa. El asistente recordará el contexto de tu conversación.",
        theme="soft"
    )
    chat_interface.launch(inbrowser=True)

# Punto de entrada del script
if __name__ == "__main__":
    main()