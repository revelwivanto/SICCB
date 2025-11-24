import torch
import torch.nn.functional as F
import types
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from modeling_siccb import Bottleneck, siccb_forward

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_DIR = "/content/drive/MyDrive/RSBP/RSBP/model/siccb_trained_model"

print("⏳ Loading Base Model...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto"
)

print("🔗 Loading LoRA Adapters...")
model = PeftModel.from_pretrained(model, ADAPTER_DIR)

print("💉 Re-injecting SICCB Layers...")
num_concepts = 128
concept_dim = 1024
hidden_size = model.config.hidden_size

# 1. Instantiate layers (Defaults to Float32)
model.legal_concept_bottleneck = Bottleneck(hidden_size, num_concepts, concept_dim)
model.concept_up_proj = torch.nn.Linear(concept_dim, hidden_size)

# 2. Load the saved weights (These are Float32 from training)
model.legal_concept_bottleneck.load_state_dict(torch.load(f"{ADAPTER_DIR}/bottleneck.pt"))
model.concept_up_proj.load_state_dict(torch.load(f"{ADAPTER_DIR}/up_proj.pt"))

# --- CRITICAL FIX: Cast to Float16 for Inference ---
# We must convert the Float32 weights down to Float16 to match the Base Model
model.legal_concept_bottleneck.to(device="cuda", dtype=torch.float16)
model.concept_up_proj.to(device="cuda", dtype=torch.float16)

# 4. Bind Forward Pass
model.forward = types.MethodType(siccb_forward, model)

print("✅ Model Reassembled and Cast to Float16.")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

# --- TEST ---
prompts = [
    "Buatkan dokumen RKS untuk pengadaan PC Workstation HP Z4",
    "Tolong draft RKS Barang perihal PC Workstation HP Z4"
]

bottlenecks = []
concept_ids = []

for prompt in prompts:
    inputs = tokenizer(f"User: {prompt}\n\nAssistant: ", return_tensors="pt").to("cuda")
    with torch.no_grad():
        # Access base model internals
        outputs = model.base_model.model.model(inputs.input_ids, attention_mask=inputs.attention_mask)
        hidden = outputs.last_hidden_state
        
        # Run bottleneck
        bn_rep, logits, cid = model.legal_concept_bottleneck(hidden, inputs.attention_mask)
        
        bottlenecks.append(bn_rep[0])
        concept_ids.append(cid[0].item())

similarity = F.cosine_similarity(bottlenecks[0].unsqueeze(0), bottlenecks[1].unsqueeze(0)).item()

print(f"\nPrompt A Concept: {concept_ids[0]}")
print(f"Prompt B Concept: {concept_ids[1]}")
print(f"Cosine Similarity: {similarity:.6f}")

if similarity > 0.95:
    print("✅ PROOF SUCCESSFUL")
else:
    print("❌ FAIL")