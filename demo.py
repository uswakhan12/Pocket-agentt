# Pocket-Agent Gradio Demo — run with: python demo.py
import gradio as gr
from inference import run

def chat(message: str, history: list) -> str:
    # Convert Gradio history (list of [user, bot] pairs) to our dictionary format
    formatted_history = []
    for user_msg, bot_msg in history:
        formatted_history.append({"role": "user", "content": user_msg})
        formatted_history.append({"role": "assistant", "content": bot_msg})
        
    # Call the inference logic
    return run(message, formatted_history)

# Create the ChatInterface
demo = gr.ChatInterface(
    fn=chat,
    title="🤖 Pocket-Agent — On-Device Mobile Assistant",
    description="Fully offline assistant. Tools: 🌤 weather | 📅 calendar | 🔄 convert | 💱 currency | 🗄 sql\nUnsupported requests get a natural refusal.",
    examples=[
        "What is the weather in Lahore?",
        "Convert 100 USD to EUR",
        "Create event 'Team Meeting' on 2025-01-15",
        "Convert 50 km to miles",
        "SELECT * FROM users WHERE active = 1",
        "Tell me a joke",
        "5000 rupees to dollars",
        "aaj ka mausam Karachi mein"
    ],
    theme=gr.themes.Soft()
)

if __name__ == "__main__":
    # Launch with public URL and bind to all interfaces
    demo.launch(share=True, server_name="0.0.0.0")
