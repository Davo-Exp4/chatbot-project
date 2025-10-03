import os
import sys
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
import json

# --- 1. Configuración del Entorno ---

def setup_environment():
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


# --- 2. Definición de la Lógica y Herramientas ---
# Base de datos simulada de precios de vuelos
TICKET_PRICES = {"london": 799, "paris": 899, "tokyo": 1400, "berlin": 499}

def get_ticket_price(destination_city: str) -> int | None:
    """
    Obtiene el precio de un ticket de avión para una ciudad de destino.

    Args:
        destination_city (str): La ciudad de destino.

    Returns:
        int | None: El precio del ticket o None si la ciudad no se encuentra.
    """
    print(f"🛠️ Llamando a la herramienta get_ticket_price para: {destination_city}")

    city = destination_city.lower()
    return TICKET_PRICES.get(city)

# Descripción de la herramienta para el modelo de OpenAI
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_ticket_price",
            "description": "Obtiene el precio de un billete de avión de ida y vuelta a una ciudad de destino. Úsalo siempre que el usuario pregunte por el coste o precio de un vuelo a una ciudad específica.",
            "parameters": {
                "type": "object",
                "properties": {
                    "destination_city": {
                        "type": "string",
                        "description": "La ciudad a la que el cliente quiere viajar, ej. 'Londres', 'Tokio'.",
                    },
                },
                "required": ["destination_city"],
            },
        },
    }
]

def handle_tool_call(client, messages,tool_call):
    """
    Ejecuta una llamada a función y devuelve la respuesta formateada.
    """
    function_name = tool_call.function.name

    if function_name == "get_ticket_price":
        # Extraer los argumentos que el modelo decidió usar
        args = json.loads(tool_call.function.arguments)
        city = args.get("destination_city")

        # Llamar a nuestra función Python real
        price = get_ticket_price(city)
        # Formatear la respuesta de la herramienta para enviarla de vuelta al modelo
        tool_response = {
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": function_name,
            "content": str(price) if price is not None else "City not found",
        }
        return tool_response
    return None


def chat(message: str, history: list):
    """
    Gestiona la conversación, orquestando las llamadas a herramientas cuando sea necesario.
    """
    # Configuraciones iniciales
    MODEL = "gpt-4o-mini"
    SYSTEM_MESSAGE = "You are a helpful assistant for an Airline called FlightAI. " \
    "Always be accurate. If you don't know the answer, say so."

    # Construir el historial de mensajes
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    for user_msg, assistant_msg in history:
        messages.append({"role": "user", "content": user_msg})
        # Importante: si la respuesta del asistente fue una llamada a herramienta, hay que reconstruirla correctamente
        if isinstance(assistant_msg, str):
             messages.append({"role": "assistant", "content": assistant_msg})

    messages.append({"role": "user", "content": message})

    # --- 1. Primera llamada a la API ---
    print("➡️ Realizando primera llamada a la API...")
    response = client.chat.completions.create(
        model=MODEL, 
        messages=messages, 
        tools=tools,
        tool_choice="auto"
    )
    response_message = response.choices[0].message

    # --- 2. Decidir si se necesita una herramienta ---
    if response_message.tool_calls:
        print("✅ LLM ha solicitado una llamada a herramienta.")
        # Añadir la petición de herramienta del LLM al historial
        messages.append(response_message)

        # Ejecutar la herramienta
        tool_response = handle_tool_call(client, messages, response_message.tool_calls[0])

        # Añadir la respuesta de la herramienta al historial
        messages.append(tool_response)

        # --- 3. Segunda llamada a la API con el resultado de la herramienta ---
        print("➡️ Realizando segunda llamada a la API con el resultado de la herramienta...")
        final_response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            
        )
        return final_response.choices[0].message.content

    # Si no hay llamada a herramienta, devolver la respuesta directamente
    print("✅ LLM ha respondido directamente.")
    return response_message.content

# --- Punto de Entrada del Script ---
if __name__ == "__main__":
    print("Iniciando Asistente de Aerolínea FlightAI...")
    api_key = setup_environment()
    client = OpenAI(api_key=api_key)

    print("🚀 Lanzando la interfaz de Gradio...")
    gr.ChatInterface(
        fn=chat, 
        title="FlightAI Assistant ✈️",
        description="Pregúntame por los precios de los vuelos a Londres, París, Tokio o Berlín."
    ).launch()