import torch
import types
import gc
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, # choose causal lm based on config
    Trainer, 
    TrainingArguments, 
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from modeling_siccb import Bottleneck, siccb_forward 

# --- CONFIGURATION ---
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATA_FILE = "/content/drive/MyDrive/RSBP/RSBP/dataset/rks_barang_dataset.jsonl"
OUTPUT_DIR = "/content/drive/MyDrive/RSBP/RSBP/model/siccb_trained_model"

MAX_SEQ_LENGTH = 1024 

# 2. Data Collator
class Phase3Collator:
    def __init__(self, tokenizer, max_length=MAX_SEQ_LENGTH):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __call__(self, batch):
        input_ids_list, attention_mask_list, labels_list = [], [], []
        
        for item in batch:
            canonical_doc = item['canonical_output']
            # Truncate doc slightly to fit prompt
            if len(canonical_doc) > self.max_length * 4: 
                canonical_doc = canonical_doc[:self.max_length * 4]
            
            if not canonical_doc.endswith(self.tokenizer.eos_token):
                canonical_doc += self.tokenizer.eos_token
                
            for prompt in item['paraphrases']:
                prompt_text = f"User: {prompt}\n\nAssistant: "
                
                # Tokenize without adding special tokens yet
                prompt_tokens = self.tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
                doc_tokens = self.tokenizer(canonical_doc, add_special_tokens=False)["input_ids"]
                
                # Stitch them together
                full_tokens = prompt_tokens + doc_tokens
                
                # TRUNCATE HARD if too long (This prevents OOM)
                if len(full_tokens) > self.max_length:
                    full_tokens = full_tokens[:self.max_length]
                
                # Create Labels (Mask out the prompt)
                # We put -100 on the prompt tokens so model doesn't learn to generate them
                # If truncation cut off the document, we just train on the part that fits.
                labels = [-100] * len(prompt_tokens) + full_tokens[len(prompt_tokens):]
                
                # If we truncated into the prompt (rare), fix labels length
                labels = labels[:len(full_tokens)]
                
                attention_mask = [1] * len(full_tokens)
                
                input_ids_list.append(torch.tensor(full_tokens, dtype=torch.long))
                attention_mask_list.append(torch.tensor(attention_mask, dtype=torch.long))
                labels_list.append(torch.tensor(labels, dtype=torch.long))
        
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id)
        attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask_list, batch_first=True, padding_value=0)
        labels = torch.nn.utils.rnn.pad_sequence(labels_list, batch_first=True, padding_value=-100)
        
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

def main():
    torch.cuda.empty_cache()
    gc.collect()

    print("Loading Tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    # biar load weights 4 bit
    print("Loading 4-bit Base Model")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    # Prepare for LoRA (Enables Gradient Checkpointing for Base Model)
    model = prepare_model_for_kbit_training(model)
    
    print("Injecting SICCB Architecture")
    # 1. Create SICCB Layers
    num_concepts = 128
    concept_dim = 1024
    hidden_size = model.config.hidden_size
    
    # Attach them to the model instance
    model.legal_concept_bottleneck = Bottleneck(hidden_size, num_concepts, concept_dim)
    model.concept_up_proj = torch.nn.Linear(concept_dim, hidden_size)
    
    # --- FIX: Use float32 for trainable params to satisfy GradScaler ---
    model.legal_concept_bottleneck.to(device="cuda", dtype=torch.float32)
    model.concept_up_proj.to(device="cuda", dtype=torch.float32)
    
    # 2. Monkey Patch the forward method
    model.forward = types.MethodType(siccb_forward, model)
    
    print("🔧 Applying LoRA...")
    peft_config = LoraConfig(
        r=8, 
        lora_alpha=32, 
        # Target ALL linear layers to save maximum memory on gradients
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, 
        bias="none", 
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    
    # Unfreeze Custom Layers
    for param in model.base_model.model.legal_concept_bottleneck.parameters():
        param.requires_grad = True
    for param in model.base_model.model.concept_up_proj.parameters():
        param.requires_grad = True
        
    model.print_trainable_parameters()
    
    print(f"📂 Loading Data from {DATA_FILE}...")
    dataset = load_dataset("json", data_files=DATA_FILE, split="train")
    
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1, 
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="no",
        fp16=True,
        gradient_checkpointing=True, 
        optim="paged_adamw_32bit", # Paged optimizer offloads to CPU if GPU full
        remove_unused_columns=False
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=Phase3Collator(tokenizer, max_length=MAX_SEQ_LENGTH)
    )
    
    print("🚀 Starting Training...")
    trainer.train()
    
    print("💾 Saving Adapter...")
    model.save_pretrained(OUTPUT_DIR)
    print("💾 Saving SICCB Layers...")
    torch.save(model.base_model.model.legal_concept_bottleneck.state_dict(), f"{OUTPUT_DIR}/bottleneck.pt")
    torch.save(model.base_model.model.concept_up_proj.state_dict(), f"{OUTPUT_DIR}/up_proj.pt")
    
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ Done! Saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()