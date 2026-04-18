import json
import torch
from datasets import Dataset
from transformers import TrainerCallback
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

SYSTEM_PROMPT = """You are Pocket-Agent, an on-device mobile assistant.
For user requests that match one of these tools, emit ONLY:
<tool_call>{"tool": "...", "args": {...}}</tool_call>
Available tools:
- weather: {"location": "string", "unit": "C|F"}
- calendar: {"action": "list|create", "date": "YYYY-MM-DD", "title": "string (optional)"}
- convert: {"value": number, "from_unit": "string", "to_unit": "string"}
- currency: {"amount": number, "from": "ISO3", "to": "ISO3"}
- sql: {"query": "string"}
For refusals respond in plain text with NO tool_call tags."""

class LossPrintingCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            print(f"Step {state.global_step}: Training Loss = {logs['loss']:.4f}")

def main():
    # Step 1 - Load model with FastLanguageModel.from_pretrained
    model_name = "unsloth/Qwen2.5-1.5B-Instruct"
    max_seq_length = 512
    load_in_4bit = True
    dtype = None

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
    )

    # Step 2 - Apply LoRA with FastLanguageModel.get_peft_model
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )

    # Step 3 - Load data/train.jsonl
    with open("data/train.jsonl", "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    formatted_texts = []
    for ex in data:
        # For each example prepend the system prompt
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + ex["messages"]
        
        # Call tokenizer.apply_chat_template
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        formatted_texts.append({"text": text})

    # Create a HuggingFace Dataset from the formatted texts
    dataset = Dataset.from_list(formatted_texts)

    # Step 4 - Train with SFTTrainer from trl using SFTConfig
    training_args = SFTConfig(
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=3,
        warmup_steps=10,
        learning_rate=2e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=20,
        output_dir="outputs/lora_adapter",
        save_strategy="epoch",
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
        callbacks=[LossPrintingCallback()]
    )

    trainer.train()

    # Step 5 - Save adapter
    model.save_pretrained("outputs/lora_adapter")
    tokenizer.save_pretrained("outputs/lora_adapter")

    print("Training complete. Adapter saved to outputs/lora_adapter/")

if __name__ == "__main__":
    main()
