import torch
import types
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from modeling_siccb import Bottleneck, siccb_forward

# --- CONFIGURATION ---
# 1. Your Hugging Face Hub ID (Create one if you haven't)
HF_REPO_ID = "repelelee/siccb-legal-specialist-v1" 
# 2. Your Local Trained Folder
ADAPTER_DIR = "./siccb_trained_model"
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("⏳ Loading Base Model (CPU to save memory for merge)...")
model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_ID,
    device_map="cpu",
    torch_dtype=torch.float16,
    trust_remote_code=True
)

print("🔗 Loading LoRA Adapters...")
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
# Merge LoRA weights into Base weights permanently
model = model.merge_and_unload()

print("💉 Re-injecting SICCB Layers & Loading Weights...")
num_concepts = 128
concept_dim = 1024
hidden_size = model.config.hidden_size

# Instantiate Layers
model.legal_concept_bottleneck = Bottleneck(hidden_size, num_concepts, concept_dim)
model.concept_up_proj = torch.nn.Linear(concept_dim, hidden_size)

# Load Trained Weights
model.legal_concept_bottleneck.load_state_dict(torch.load(f"{ADAPTER_DIR}/bottleneck.pt"))
model.concept_up_proj.load_state_dict(torch.load(f"{ADAPTER_DIR}/up_proj.pt"))

# Cast to float16 to match the merged base
model.legal_concept_bottleneck.to(dtype=torch.float16)
model.concept_up_proj.to(dtype=torch.float16)

# Monkey Patch Forward Pass
model.forward = types.MethodType(siccb_forward, model)

print(f"🚀 Pushing to Hugging Face Hub: {HF_REPO_ID}...")
# Login first in terminal: huggingface-cli login
model.push_to_hub(HF_REPO_ID)

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
tokenizer.push_to_hub(HF_REPO_ID)

# ALSO Upload your custom modeling file so the Hub knows how to run it
# This is critical for the API to work without complex code
import shutil
shutil.copy("modeling_siccb.py", "modeling_siccb.py.bak") # Backup
from huggingface_hub import HfApi
api = HfApi()
api.upload_file(
    path_or_fileobj="modeling_siccb.py",
    path_in_repo="modeling_siccb.py",
    repo_id=HF_REPO_ID
)

print("✅ Done! Model is live on Hugging Face.")