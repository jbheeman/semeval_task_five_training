import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import os
from typing import List, Dict, Any

# Configuration
MODEL_PATH = "/home/jovyan/weights"
DATA_PATH = "/home/jovyan/data/processed_train_data.json"
OUTPUT_PATH = "/pvcvolume/reasoning_traces.json"
BATCH_SIZE = 4  # Process multiple prompts at once for efficiency
MAX_NEW_TOKENS = 400  # Limit output tokens
TORCH_DTYPE = torch.bfloat16
DEVICE_MAP = "auto"  # Automatically distribute across available GPUs

def load_model_and_tokenizer():
    """Load the model and tokenizer from local weights."""
    print(f"Loading model and tokenizer from {MODEL_PATH}...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=TORCH_DTYPE,
        device_map=DEVICE_MAP,
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    
    print(f"Model loaded. Device map: {model.hf_device_map if hasattr(model, 'hf_device_map') else 'N/A'}")
    return model, tokenizer

def load_data(file_path: str) -> List[Dict[str, Any]]:
    """Load the processed data with prompts."""
    print(f"Loading data from {file_path}...")
    with open(file_path, 'r') as f:
        data = json.load(f)
    print(f"Loaded {len(data)} entries")
    return data

def format_prompt_for_model(prompt_text: str, tokenizer) -> str:
    """Format the prompt using the model's chat template."""
    try:
        messages = [
            {"role": "user", "content": prompt_text}
        ]
        formatted_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return formatted_text
    except Exception:
        # Fallback: if chat template doesn't work, return prompt as-is
        return prompt_text

def generate_reasoning_trace(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt_text: str,
    max_new_tokens: int = MAX_NEW_TOKENS
) -> str:
    """Generate a reasoning trace for a single prompt."""
    # Format prompt using chat template
    formatted_prompt = format_prompt_for_model(prompt_text, tokenizer)
    
    # Tokenize
    # Get the device of the first parameter (works with device_map="auto")
    device = next(model.parameters()).device
    model_inputs = tokenizer([formatted_prompt], return_tensors="pt").to(device)
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode only the new tokens
    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()
    reasoning_trace = tokenizer.decode(output_ids, skip_special_tokens=True)
    
    return reasoning_trace.strip()

def process_batch(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    batch: List[Dict[str, Any]]
) -> List[str]:
    """Process a batch of prompts."""
    prompts = [entry['prompt'] for entry in batch]
    formatted_prompts = [format_prompt_for_model(p, tokenizer) for p in prompts]
    
    # Tokenize batch
    # Get the device of the first parameter (works with device_map="auto")
    device = next(model.parameters()).device
    model_inputs = tokenizer(
        formatted_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048  # Reasonable context limit
    ).to(device)
    
    # Generate for batch
    reasoning_traces = []
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode each response
    for i, generated_id in enumerate(generated_ids):
        input_length = len(model_inputs.input_ids[i])
        output_ids = generated_id[input_length:].tolist()
        reasoning_trace = tokenizer.decode(output_ids, skip_special_tokens=True)
        reasoning_traces.append(reasoning_trace.strip())
    
    return reasoning_traces

def save_results(results: List[Dict[str, Any]], output_path: str):
    """Save results to JSON file."""
    print(f"Saving results to {output_path}...")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results")

def main():
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer()
    
    # Load data
    data = load_data(DATA_PATH)
    
    # Check if output file exists and load existing results
    results = []
    start_idx = 0
    if os.path.exists(OUTPUT_PATH):
        print(f"Found existing output file. Loading...")
        with open(OUTPUT_PATH, 'r') as f:
            results = json.load(f)
        start_idx = len(results)
        print(f"Resuming from index {start_idx}")
    
    # Process data in batches
    print(f"Generating reasoning traces (max {MAX_NEW_TOKENS} tokens each)...")
    
    try:
        for i in tqdm(range(start_idx, len(data), BATCH_SIZE), desc="Processing batches"):
            batch = data[i:i+BATCH_SIZE]
            
            try:
                # Generate reasoning traces for batch
                reasoning_traces = process_batch(model, tokenizer, batch)
                
                # Add reasoning traces to results
                for entry, trace in zip(batch, reasoning_traces):
                    result_entry = entry.copy()
                    result_entry['reasoning_trace'] = trace
                    result_entry['trace_length'] = len(trace.split())
                    results.append(result_entry)
                
                # Save progress every 100 batches
                if (i // BATCH_SIZE + 1) % 100 == 0:
                    save_results(results, OUTPUT_PATH)
                    print(f"Progress saved: {len(results)}/{len(data)} completed")
            
            except Exception as e:
                print(f"Error processing batch starting at index {i}: {e}")
                # Try processing individually
                for entry in batch:
                    try:
                        trace = generate_reasoning_trace(model, tokenizer, entry['prompt'])
                        result_entry = entry.copy()
                        result_entry['reasoning_trace'] = trace
                        result_entry['trace_length'] = len(trace.split())
                        results.append(result_entry)
                    except Exception as e2:
                        print(f"Error processing individual entry {entry.get('entry_id', 'unknown')}: {e2}")
                        # Add entry without trace
                        result_entry = entry.copy()
                        result_entry['reasoning_trace'] = ""
                        result_entry['trace_length'] = 0
                        result_entry['error'] = str(e2)
                        results.append(result_entry)
        
        # Final save
        save_results(results, OUTPUT_PATH)
        print(f"\nCompleted! Generated {len(results)} reasoning traces.")
        print(f"Results saved to {OUTPUT_PATH}")
        
    except KeyboardInterrupt:
        print("\nInterrupted by user. Saving progress...")
        save_results(results, OUTPUT_PATH)
        print(f"Progress saved: {len(results)}/{len(data)} completed")

if __name__ == '__main__':
    main()
