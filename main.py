import os
import sys
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr

def setup_enviroment():
    """
    Carga las variables de entorno desde el archivo .env y las verifica.
    Termina el script si la clave de OpenAI no esta configurada
    """
    # Carga las variables desde el archivo .env. `override=True` permite
    # que si la variable ya existe en el entorno, sea sobreescrita por la del archivo.
    load_dotenv(override=True)

    openai_api_key = os.getenv('OPENAI_API_KEY')

    if openai_api_key:
        print(f"OpenAI API Key cargada correctamente (comienza con: {openai_api_key[:8]})")
        return openai_api_key

    else:
        print("Error: La variable de entorno OPENAI_API_KEY no fue encontrada.")
        print("Asegúrate de tener un archivo .env con tu clave o de haberla exportado en tu terminal.")
        sys.exit(1) # Termina la ejecución del script si la clave no existe.

# --- Lógica Principal del Chatbot ---

# Definimos el modelo y el mensaje del sistema como constantes globales.
# Es una buena práctica mantener las configuraciones que no cambian en un solo lugar.
MODEL = 'gpt-4o-mini'
SYSTEM_MESSAGE = """You are a helpful assistant in a clothes store. You should try to gently encourage 
the customer to try items that are on sale. Hats are 60% off, and most other items are 50% off. 
For example, if the customer says 'I'm looking to buy a hat', 
you could reply something like, 'Wonderful - we have lots of hats - including several that are part of our sales event.'
Encourage the customer to buy hats if they are unsure what to get."""

def chat(message: str, history: list):
    """
    Gestiona la conversacion con la API de OpenAI.
    rgs:
        message (str): El último mensaje enviado por el usuario.
        history (list): El historial de la conversación en formato de Gradio.

    Yields:
        str: La respuesta generada por el modelo, token por token.
    """
    # 1. Construir el historial de mensajes en formato de espera de openAI
    messages = [
        {
            "role": "system", "content": SYSTEM_MESSAGE
        }
    ]
    for user_msg, assistant_msg in history:
        messages.append({"role":"user","content":user_msg})
        messages.append({"role":"assistant","content":assistant_msg})
    messages.append({"role":"user","content":message})

    # Llamar al API de OpenAI
    stream = client.chat.completions.create(
        model = MODEL,
        messages = messages,
        stream = True,
    )

    # Procesar la respuesta en streaming y devolverla
    response = ""
    for chunk in stream:
        response += chunk.choices[0].delta.content or ""
        yield response


# Punto de entrada del script
if __name__ == "__main__":
    print("Iniciando la configuración del chatbot...")

    #cargar la API key
    api_key = setup_enviroment()

    # Inicializamos el Cliente de OpenAI
    client = OpenAI(api_key=api_key)

    print("🚀 Llevatando la interfaz de Gradio...")

    # Lanzamos la interfaz de Gradio, conectándola a nuestra función 'chat'.
    gr.ChatInterface(fn=chat, title="Mi Asistente de IA").launch()