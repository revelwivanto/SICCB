import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
from dataclasses import dataclass
from typing import Optional, Tuple

@dataclass
class SICCBCausalLMOutput(CausalLMOutputWithPast):
    concept_logits: Optional[torch.FloatTensor] = None
    concept_id: Optional[torch.LongTensor] = None

class Bottleneck(nn.Module):
    def __init__(self, input_dim: int, num_legal_concepts: int = 128, concept_dim: int = 1024):
        super().__init__()
        self.num_legal_concepts = num_legal_concepts
        self.concept_dim = concept_dim
        
        # Concept embedding matrix
        self.concept_embeddings = nn.Parameter(torch.randn(num_legal_concepts, concept_dim) * 0.02)
        
        # Projections
        self.query_proj = nn.Linear(input_dim, concept_dim)
        self.key_proj = nn.Linear(concept_dim, concept_dim)
        
        # Temperature buffer
        self.register_buffer('temperature', torch.tensor(1.0))

    def forward(self, hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        # 1. Masked Mean Pooling
        if attention_mask is not None:
            # --- FIX A: Cast mask to match hidden_states dtype (Float16) ---
            mask_expanded = attention_mask.unsqueeze(-1).to(hidden_states.dtype)
            
            # Zero out padding
            masked_hidden = hidden_states * mask_expanded
            sum_hidden = torch.sum(masked_hidden, dim=1)
            
            # Avoid division by zero
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_hidden / sum_mask
        else:
            pooled = hidden_states.mean(dim=1)

        # --- FIX B: Force Cast pooled to match the weights ---
        # This prevents the "Float vs Half" error by forcing input to match layer
        target_dtype = self.query_proj.weight.dtype
        if pooled.dtype != target_dtype:
            pooled = pooled.to(target_dtype)

        # 2. Bottleneck Logic (This is where it crashed before)
        query = self.query_proj(pooled)
        keys = self.key_proj(self.concept_embeddings)
        
        concept_logits = torch.matmul(query, keys.T) 
        
        # 3. Straight-Through Gumbel Softmax
        concept_probs = F.gumbel_softmax(concept_logits, tau=self.temperature, hard=True, dim=-1)
        
        bottleneck_rep = torch.matmul(concept_probs, self.concept_embeddings)
        concept_id = torch.argmax(concept_logits, dim=-1)
        
        return bottleneck_rep, concept_logits, concept_id

# --- INJECTION FUNCTION ---
def siccb_forward(
    self,
    input_ids: Optional[torch.LongTensor] = None,
    attention_mask: Optional[torch.Tensor] = None,
    labels: Optional[torch.LongTensor] = None,
    return_dict: Optional[bool] = None,
    **kwargs
):
    # 1. Run Base Model (Encoder)
    outputs = self.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        **kwargs
    )
    hidden_states = outputs.last_hidden_state
    
    # 2. Run Bottleneck
    bottleneck_rep, concept_logits, concept_id = self.legal_concept_bottleneck(
        hidden_states, 
        attention_mask=attention_mask
    )
    
    # 3. Up-Project and Inject
    # Ensure bottleneck_rep matches up_proj dtype
    target_dtype = self.concept_up_proj.weight.dtype
    if bottleneck_rep.dtype != target_dtype:
        bottleneck_rep = bottleneck_rep.to(target_dtype)
        
    injected_concept = self.concept_up_proj(bottleneck_rep)
    
    # Broadcasting addition
    decoder_inputs = hidden_states + injected_concept.unsqueeze(1)
    
    # 4. Run LM Head
    logits = self.lm_head(decoder_inputs)
    
    # 5. Calculate Loss
    loss = None
    if labels is not None:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

    if not return_dict:
        return (loss, logits) if loss is not None else (logits,)
    
    return SICCBCausalLMOutput(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        concept_logits=concept_logits,
        concept_id=concept_id,
    )