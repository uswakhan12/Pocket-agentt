import os
import glob
from unsloth import FastLanguageModel

def main():
    # Step 1 - Load the adapter from outputs/lora_adapter/
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="outputs/lora_adapter/",
        max_seq_length=512,
        load_in_4bit=True,
    )

    # Step 2 - Export to GGUF
    model.save_pretrained_gguf(
        "outputs/pocket_agent",
        tokenizer=tokenizer,
        quantization_method="q4_k_m",
    )

    # Step 3 - Find all .gguf files in outputs/ and print sizes in MB
    print("\n--- GGUF Files ---")
    gguf_files = glob.glob("outputs/*.gguf")
    for file_path in gguf_files:
        size_bytes = os.path.getsize(file_path)
        size_mb = size_bytes / (1024 * 1024)
        print(f"{os.path.basename(file_path)}: {size_mb:.2f} MB")
    print("------------------\n")

    # Step 4 - Print this exact message at the end
    print("✅ Quantization complete!")
    print("📦 File: outputs/pocket_agent-Q4_K_M.gguf")
    print("💡 For ≤500MB gate: rerun with quantization_method='q3_k_m'")
    print("📤 Next step: upload the .gguf file to HuggingFace Hub and update setup.sh with your repo ID")

if __name__ == "__main__":
    main()
