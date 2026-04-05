import json
import os
from datasets import Dataset
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model  # Import LoraConfig from peft library
from peft import TaskType
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--file_path', required=True)
parser.add_argument('--model_path', required=True)
args = parser.parse_args()

file_path = args.file_path
model_path = args.model_path

# Load the base model
oldmodel = AutoModelForCausalLM.from_pretrained(
    model_path, 
    trust_remote_code=True, 
    use_safetensors=True,
    torch_dtype=torch.float16,
    attn_implementation="flash_attention_2", 
    device_map='auto'
)

try:
    # Open the file and read data in read mode
    with open(file_path, 'r', encoding='utf-8') as f:
        # Read data from file using json.load
        loaded_samples = json.load(f)
except FileNotFoundError:
    print(f"File {file_path} not found, please check the file path.")
except json.JSONDecodeError:
    print(f"Failed to parse JSON data in {file_path}, please ensure the file format is correct.")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, trust_remote_code=True)
# Modify padding_side to 'left'
tokenizer.padding_side = 'left'

def process_func(example):
    MAX_LENGTH = 740    # Llama tokenizer splits a Chinese character into multiple tokens, so we need to increase the maximum length to ensure data integrity
    input_ids, attention_mask, labels = [], [], []
    instruction = tokenizer(f"User: {example['instruction']+example['input']}\n\n", add_special_tokens=False)  # add_special_tokens: do not add special tokens at the beginning
    response = tokenizer(f"Assistant: {example['output']}<｜end▁of▁sentence｜>", add_special_tokens=False)
    input_ids = instruction["input_ids"] + response["input_ids"] + [tokenizer.pad_token_id]
    attention_mask = instruction["attention_mask"] + response["attention_mask"] + [1]  # Supplement with 1 because we need to pay attention to the eos token
    labels = [-100] * len(instruction["input_ids"]) + response["input_ids"] + [tokenizer.pad_token_id]  
    if len(input_ids) > MAX_LENGTH:  # Truncate if exceeding maximum length
        input_ids = input_ids[:MAX_LENGTH]
        attention_mask = attention_mask[:MAX_LENGTH]
        labels = labels[:MAX_LENGTH]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

# Create dataset
dataset = Dataset.from_list(loaded_samples)
tokenized_id = dataset.map(process_func)

# Configure LoRA
config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    # Names of model layers to train, mainly attention layers. Different models have different layer names. Can pass array, string, or regular expression.
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    inference_mode=False, # False: training mode, True: inference mode
    r=16, # LoRA rank
    lora_alpha=32, # LoRA alpha, refer to LoRA principle for specific function
    lora_dropout=0.1# Dropout rate
)

# Wrap the model with PEFT
model = get_peft_model(oldmodel, config)  # Pass the model and configuration to peft's get_peft_model function, return a new model

# Ensure LoRA layer parameters are trainable
for name, param in model.named_parameters():
    if 'lora' in name:
        param.requires_grad = True
    else:
        param.requires_grad = False  # Ensure non-LoRA layers are not trainable
model.to('cuda')

# Print number of trainable parameters for checking
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Number of trainable parameters: {trainable_params}")

# Configure training arguments
args = TrainingArguments(
    output_dir="./output/new_qwen",  
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,
    logging_steps=10,
    num_train_epochs=3,
    save_steps=100,
    learning_rate=1e-4,
    save_on_each_node=True,
    gradient_checkpointing=False,
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_id,
    data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
)

# Start training
trainer.train()

# Merge and save the model
try:
    # Merge adapter into the model (remove adapter dependency)
    model = model.merge_and_unload()
    model.save_pretrained("./output/new_qwen")
    tokenizer.save_pretrained("./output/new_qwen")
except Exception as e:
    print(f"Error occurred while merging and saving the model: {e}")