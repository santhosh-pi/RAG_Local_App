# model_loader.py
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

def load_local_qwen():
    model_name = "Qwen/Qwen1.5-0.5B"
    print("⏳ Loading Qwen model locally...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    local_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.5,
        repetition_penalty=1.1,
    )
    print("✅ Qwen model loaded successfully.")
    return local_pipeline
