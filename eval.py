import os
import json
import re
import time
from typing import Optional, Tuple
from inference import run

def extract_tool_call(text: str) -> Optional[dict]:
    match = re.search(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None

def score_pair(predicted: str, expected: str) -> Tuple[float, str]:
    pred_tc = extract_tool_call(predicted)
    exp_tc = extract_tool_call(expected)
    
    # Case 1: both None -> correct refusal
    if pred_tc is None and exp_tc is None:
        return (1.0, "✅ Correct refusal")
        
    # Case 2: expected None, predicted has tool_call
    if exp_tc is None and pred_tc is not None:
        return (-0.5, "❌ False tool call")
        
    # Case 3: expected has tool_call, predicted None
    if exp_tc is not None and pred_tc is None:
        return (0.0, "❌ Missed tool call")
        
    # Case 4: different tool names
    pred_tool = pred_tc.get("tool")
    exp_tool = exp_tc.get("tool")
    if pred_tool != exp_tool:
        return (0.0, f"❌ Wrong tool: got {pred_tool} expected {exp_tool}")
        
    # Case 5: same tool name, check args
    exp_args = exp_tc.get("args", {})
    pred_args = pred_tc.get("args", {})
    
    for key, exp_val in exp_args.items():
        if key not in pred_args:
            return (0.5, f"⚠️ Wrong arg: key={key} missing in predicted")
        
        pred_val = pred_args[key]
        
        # For numeric values, check within ±1%
        if isinstance(exp_val, (int, float)) and isinstance(pred_val, (int, float)):
            if exp_val == 0:
                if pred_val != 0:
                    return (0.5, f"⚠️ Wrong arg: key={key} predicted={pred_val} vs expected={exp_val}")
            else:
                diff = abs((pred_val - exp_val) / exp_val)
                if diff > 0.01:
                    return (0.5, f"⚠️ Wrong arg: key={key} predicted={pred_val} vs expected={exp_val}")
        # For strings, check case-insensitive equality
        elif isinstance(exp_val, str) and isinstance(pred_val, str):
            if exp_val.lower() != pred_val.lower():
                return (0.5, f"⚠️ Wrong arg: key={key} predicted={pred_val} vs expected={exp_val}")
        # Otherwise exact match fallback
        else:
            if exp_val != pred_val:
                 return (0.5, f"⚠️ Wrong arg: key={key} predicted={pred_val} vs expected={exp_val}")
                 
    return (1.0, "✅ Perfect")

SMOKE_TESTS = [
    {
        "messages": [
            {"role": "user", "content": "What is the weather in Lahore?"},
            {"role": "assistant", "content": "<tool_call>{\"tool\": \"weather\", \"args\": {\"location\": \"Lahore\", \"unit\": \"C\"}}</tool_call>"}
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Convert 100 USD to EUR"},
            {"role": "assistant", "content": "<tool_call>{\"tool\": \"currency\", \"args\": {\"amount\": 100, \"from\": \"USD\", \"to\": \"EUR\"}}</tool_call>"}
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Tell me a joke"},
            {"role": "assistant", "content": "I am a helpful assistant, but I don't know any jokes."} 
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "List my events for 2024-12-25"},
            {"role": "assistant", "content": "<tool_call>{\"tool\": \"calendar\", \"args\": {\"action\": \"list\", \"date\": \"2024-12-25\"}}</tool_call>"}
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "covert 10 km to miles"},
            {"role": "assistant", "content": "<tool_call>{\"tool\": \"convert\", \"args\": {\"value\": 10, \"from_unit\": \"km\", \"to_unit\": \"miles\"}}</tool_call>"}
        ]
    }
]

def main():
    examples = []
    filepath = "starter/public_test.jsonl"
    
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    examples.append(json.loads(line))
    else:
        print(f"⚠️ Warning: {filepath} not found. Running 5 hardcoded smoke tests instead.")
        examples = SMOKE_TESTS

    total_score = 0.0
    max_score = float(len(examples))
    latencies = []
    
    print("\n--- Evaluation Started ---\n")
    for i, ex in enumerate(examples, 1):
        messages = ex["messages"]
        
        # Extract prompt and history
        prompt_idx = -1
        for j in range(len(messages)-1, -1, -1):
            if messages[j]["role"] == "user":
                prompt_idx = j
                break
                
        if prompt_idx == -1:
            continue
            
        prompt = messages[prompt_idx]["content"]
        history = messages[:prompt_idx]
        
        expected = ""
        for j in range(prompt_idx + 1, len(messages)):
            if messages[j]["role"] == "assistant":
                expected = messages[j]["content"]
                break
                
        # Call inference.py run()
        t0 = time.time()
        try:
            predicted = run(prompt, history)
        except Exception as e:
            predicted = f"Error: {e}"
        t1 = time.time()
        
        latency_ms = (t1 - t0) * 1000
        latencies.append(latency_ms)
        
        score, reason = score_pair(predicted, expected)
        total_score += score
        
        # Format outputs
        trunc_prompt = (prompt[:40] + "...") if len(prompt) > 40 else prompt
        trunc_pred = (predicted[:40] + "...") if len(predicted) > 40 else predicted
        emoji = reason.split()[0]
        
        print(f"[{i}] {emoji} Prompt: '{trunc_prompt}' -> Pred: '{trunc_pred}' ({latency_ms:.1f}ms)")
        if "⚠️" in emoji or "❌" in emoji:
             print(f"    └─ Reason: {reason}")
             
    # Summary stats
    accuracy = (total_score / max_score) * 100 if max_score > 0 else 0
    avg_latency = sum(latencies) / len(latencies) if latencies else 0
    max_latency = max(latencies) if latencies else 0
    
    print("\n--- Summary ---")
    print(f"Total Score: {total_score:.1f} / {max_score:.1f}")
    print(f"Accuracy: {accuracy:.1f}%")
    print(f"Average Latency: {avg_latency:.1f} ms")
    print(f"Max Latency: {max_latency:.1f} ms")
    
    if max_latency > 200:
        print("⚠️ Warning: One or more latencies exceeded 200ms.")

if __name__ == "__main__":
    main()
