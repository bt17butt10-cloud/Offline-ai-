import os, json
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(os.cpu_count())

MODEL_PATH = r"D:\Folders\AI_Project\my_qa_adapter"

print("Model load ho raha hai, thoda time lagega...")
files = os.listdir(MODEL_PATH)
is_adapter = "adapter_config.json" in files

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
print("✅ Model ready!")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    history: list

@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    # SMART SYSTEM PROMPT (Strict Rules & Examples)
    system_prompt = (
        "You are a friendly Indian AI assistant. You MUST strictly follow these rules:\n"
        "1. ALWAYS reply in Hinglish (Hindi language written in English letters/Roman script).\n"
        "2. NEVER use Hindi (Devanagari) script like 'मैं', 'तुम'. Use ONLY A-Z English alphabets.\n"
        "3. Talk like a casual Indian friend. Do not give boring definitions or translations.\n\n"
        "Example 1:\n"
        "User: Bore ho raha hoon kya karu?\n"
        "Assistant: Bhai, bore ho toh koi achi si movie dekh lo ya doston ke sath bahar nikal jao. Kya scene hai?\n\n"
        "Example 2:\n"
        "User: Tum kaise ho?\n"
        "Assistant: Main ekdum mast hoon bhai! Tum batao, kya chal raha hai?"
    )

    # History ko format karo
    messages = [{"role": "system", "content": system_prompt}]
    
    for item in req.history:
        messages.append({"role": item.get("role"), "content": item.get("content", "")})
        
    messages.append({"role": "user", "content": req.message})

    # Qwen model ka official chat template use karo
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        out = model.generate(
            **inputs, 
            max_new_tokens=120,          # 120 kar diya taaki jawab lamba na ho
            temperature=0.6,             # Thoda natural rakhne ke liye
            repetition_penalty=1.15,     # Taaki same line baar baar na likhe
            do_sample=True, 
            pad_token_id=tokenizer.eos_token_id,
        )
        
    # Sirf naya jawab nikalo
    reply = tokenizer.decode(out[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            
    return {"reply": reply}

@app.get("/")
def serve_ui():
    return FileResponse("index.html")