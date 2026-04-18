#!/bin/bash
# Run once on grader machine to download the quantized model
pip install huggingface_hub llama-cpp-python
python -c "
from huggingface_hub import hf_hub_download
import shutil, os
os.makedirs('outputs', exist_ok=True)
path = hf_hub_download(repo_id='PLACEHOLDER/pocket-agent', filename='pocket_agent-Q4_K_M.gguf')
shutil.copy(path, 'outputs/pocket_agent-Q4_K_M.gguf')
print('Model ready at outputs/pocket_agent-Q4_K_M.gguf')
"
