import os
import re
import json
from llama_cpp import Llama

_SYSTEM = """You are Pocket-Agent, an on-device mobile assistant.
For user requests that match one of these tools, emit ONLY:
<tool_call>{"tool": "...", "args": {...}}</tool_call>
Available tools:
- weather: {"location": "string", "unit": "C|F"}
- calendar: {"action": "list|create", "date": "YYYY-MM-DD", "title": "string (optional)"}
- convert: {"value": number, "from_unit": "string", "to_unit": "string"}
- currency: {"amount": number, "from": "ISO3", "to": "ISO3"}
- sql: {"query": "string"}
For refusals (chitchat, impossible tools, ambiguous references with no prior history) respond in plain text with NO tool_call tags."""

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "pocket_agent-Q4_K_M.gguf")

_llm = None

def _get_llm():
    global _llm
    if _llm is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Model not found. Run: bash setup.sh")
        _llm = Llama(model_path=MODEL_PATH, n_ctx=2048, n_threads=4, n_gpu_layers=0, verbose=False)
    return _llm

def run(prompt: str, history: list[dict]) -> str:
    llm = _get_llm()
    messages = [{"role": "system", "content": _SYSTEM}] + history + [{"role": "user", "content": prompt}]
    
    response = llm.create_chat_completion(
        messages=messages, 
        max_tokens=256, 
        temperature=0.0
    )
    
    output = response["choices"][0]["message"]["content"]
    
    # Post-process to close tool_call tag if missing
    if "<tool_call>" in output and "</tool_call>" not in output:
        output += "</tool_call>"
        
    return output.strip()

if __name__ == "__main__":
    test_cases = [
        ("What is the weather in Lahore?", []),
        ("Convert 100 USD to EUR", []),
        ("Tell me a joke", []),
        ("And convert that to GBP", [{"role":"user","content":"Convert 100 USD to EUR"},{"role":"assistant","content":"<tool_call>{\"tool\":\"currency\",\"args\":{\"amount\":100,\"from\":\"USD\",\"to\":\"EUR\"}}</tool_call>"}])
    ]
    
    for i, (prompt, history) in enumerate(test_cases, 1):
        print(f"--- Test Case {i} ---")
        print(f"Prompt: {prompt}")
        print(f"History: {history}")
        try:
            result = run(prompt, history)
            print(f"Output:\n{result}\n")
        except Exception as e:
            print(f"Error: {e}\n")
