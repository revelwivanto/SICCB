import torch
import types
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextStreamer
from peft import PeftModel
from modeling_siccb import Bottleneck, siccb_forward

# --- CONFIGURATION ---
BASE_MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
ADAPTER_DIR = "/content/drive/MyDrive/RSBP/RSBP/model/siccb_trained_model" # Path to your saved model

def load_model():
    print("⏳ Loading Base Model (4-bit)...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID, 
        quantization_config=bnb_config, 
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

    print("🔗 Loading LoRA Adapters...")
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)

    print("💉 Re-injecting SICCB Architecture...")
    # 1. Recreate Layers (Must match training dims)
    num_concepts = 128
    concept_dim = 1024
    hidden_size = model.config.hidden_size

    model.legal_concept_bottleneck = Bottleneck(hidden_size, num_concepts, concept_dim)
    model.concept_up_proj = torch.nn.Linear(concept_dim, hidden_size)

    # 2. Load Custom Weights
    try:
        model.legal_concept_bottleneck.load_state_dict(torch.load(f"{ADAPTER_DIR}/bottleneck.pt"))
        model.concept_up_proj.load_state_dict(torch.load(f"{ADAPTER_DIR}/up_proj.pt"))
        print("   ✅ Custom weights loaded.")
    except FileNotFoundError:
        print("   ❌ Error: Custom weights (.pt files) not found in adapter dir.")
        exit()

    # 3. Cast to Float16 (Crucial for inference on T4/3050)
    model.legal_concept_bottleneck.to(device="cuda", dtype=torch.float16)
    model.concept_up_proj.to(device="cuda", dtype=torch.float16)

    # 4. Bind Forward Pass
    model.forward = types.MethodType(siccb_forward, model)
    
    return model, tokenizer

def generate_rks(model, tokenizer, user_prompt):
    """
    Generates the RKS document.
    """
    # Format prompt exactly like training
    full_prompt = f"User: {user_prompt}\n\nAssistant: "
    
    inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda")
    
    print(f"\n📝 Generating Document for: '{user_prompt}'")
    print("-" * 40)

    # Streamer allows you to see text as it's being generated (Matrix style)
    streamer = TextStreamer(tokenizer, skip_prompt=True)

    # Generation Config
    # We use Greedy Search (do_sample=False) to demonstrate INVARIANCE
    # The Bottleneck forces the structure, Greedy forces the words.
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=2000,   # Long generation for RKS
            do_sample=False,       # Deterministic (High Stability)
            temperature=None,      # Ignored if do_sample=False
            top_p=None,            # Ignored if do_sample=False
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer      # Stream output to console
        )

    print("\n" + "-" * 40)
    print("✅ Generation Complete.")

if __name__ == "__main__":
    model, tokenizer = load_model()
    
    while True:
        user_input = input("\nEnter Prompt (or 'q' to quit): ")
        if user_input.lower() == 'q': break
        
        generate_rks(model, tokenizer, user_input)