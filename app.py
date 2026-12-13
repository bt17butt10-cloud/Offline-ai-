import os, json
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- SPEED FIX: CPU Threads ---
torch.set_num_threads(os.cpu_count())

# ---- TUMHARA PATH ----
MODEL_PATH = r"D:\Folders\AI_Project\my_qa_adapter"
# ----------------------

if not os.path.isdir(MODEL_PATH):
    print(f"❌ Model folder nahi mila: {MODEL_PATH}")
    exit()

files = os.listdir(MODEL_PATH)
is_adapter = "adapter_config.json" in files

print("Model load ho raha hai, thoda time lagega...")

if is_adapter:
    from peft import PeftModel
    with open(os.path.join(MODEL_PATH, "adapter_config.json")) as f:
        cfg = json.load(f)
    base_name = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-1.5B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_name, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, MODEL_PATH)
else:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.float16, device_map="cpu", low_cpu_mem_usage=True,
    )

model.eval()
print("✅ Model ready! UI khul raha hai...")

# --- MEMORY (Chat History) WALA FUNCTION ---
def chat(message, history):
    # Pichli baatein (history) ko prompt mein add karo
    prompt = ""
    for item in history:
        # Agar naya Gradio format (dictionary) ho
        if isinstance(item, dict):
            if item.get("role") == "user":
                prompt += f"Question: {item.get('content', '')}\n"
            elif item.get("role") == "assistant":
                prompt += f"Answer: {item.get('content', '')}\n"
        # Agar purana Gradio format (tuple/list) ho
        elif isinstance(item, (tuple, list)):
            user_msg = item[0] if len(item) > 0 else ""
            bot_msg = item[1] if len(item) > 1 else ""
            prompt += f"Question: {user_msg}\nAnswer: {bot_msg}\n"
    
    # Naya sawal
    prompt += f"Question: {message}\nAnswer:"
    
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=60,  # Speed ke liye 60 kar diya
            temperature=0.5,
            do_sample=True, 
            pad_token_id=tokenizer.eos_token_id,
        )
        
    full = tokenizer.decode(out[0], skip_special_tokens=True)
    
    # Sirf naya jawab nikaalo (prompt ko hata kar)
    reply = full.split(prompt)[-1].strip() if prompt in full else full.strip()
    
    # Extra bakwaas (agar AI khud sawal banane lage) usko hatao
    for stop in ["\nExplanation:", "\nQuestion:", "\nAnswer:"]:
        if stop in reply:
            reply = reply.split(stop, 1)[0].strip()
            
    return reply

# --- GRADIO UI ---
demo = gr.ChatInterface(
    fn=chat,
    title="Mera Local AI (Offline)",
    description="Emotional, Coding Expert aur Memory wala AI. Sab kuch offline chal raha hai.",
)

demo.launch(server_name="127.0.0.1", server_port=7860)