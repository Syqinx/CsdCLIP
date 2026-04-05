import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
from peft import PeftConfig
from peft import TaskType
from tqdm import tqdm
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model_path',  required=True)
parser.add_argument('--lora_path',   required=True)
parser.add_argument('--input_file',  required=True)
parser.add_argument('--output_file', required=True)
args = parser.parse_args()

model_path  = args.model_path
lora_path   = args.lora_path
input_file  = args.input_file
output_file = args.output_file
# System message content
system_content = (
    "###Please parse the sentence in the following format:\n"
    "1.Time/location/person extraction\n"
    "2.Search intent classification (simple/complex/none)\n"
    "3.Expression optimization\n"
    "4.Multi-agent logical relationship analysis (AND/NOT/none)\n"
    "###Output format\n"
    "Time:[extracted time], Location:[extracted location], Person:[extracted person]|[simple/complex/none]|Expression optimization:[optimized phrase]|Multi-agent logical relationship analysis:[AND/NOT/none] \n"
    "###Processing rules\n"
    "1.Time/location/person extraction: Note that the minimum unit of time is day, such as January 6th, last week, Spring Festival, last year, etc. Descriptions like \"early morning\", \"during morning run\", \"during lunch\", \"evening\", and \"late night\" do not belong to time; Location refers to a unique geographical area with positioning, such as Haidian District, Sanya, Spain, etc.; Person can only be a name or a title for acquaintances, such as \"Zhang San\", \"mother\", \"uncle\", \"Xiaobao\", etc.; if it does not meet this condition, fill in \"none\"!\n"
    "2.Search intent: -Simple: single subject + single feature (e.g., girl in red dress) -Complex: multiple subjects + multiple features + actions (e.g., man in blue shirt running with a spotted dog) -None: pure operation instructions (e.g., create a new folder)\n"
    "3.Expression optimization: On the basis of removing the extracted time, location, and person, retain as much information from the original sentence as possible. Time and location that are not extracted should be retained. -Remove redundant quantifiers (e.g., \"a\", \"one\") -Split compound features (e.g., \"a person in a white T-shirt holding a yellow dog\" → \"a person in a white T-shirt, a person holding a yellow dog\")\n"
    "4.Multi-agent logical relationship analysis: -AND: multiple subjects coexist (e.g., a boy and a girl are having a picnic) -NOT: exclude specific features (e.g., there is no sun umbrella in the photo) -None: single subject with no additional conditions\n"
    "5.Do not repeat the input content as it is! Output strictly according to the output format, and do not output any extra content\n"
    "###Input and output examples"
    "\nuser:A daughter in a floral skirt is playing with a gray rabbit on the grass, and there is no one else"
    "\nassistant:Time: none, Location: none, Person: daughter|Search intent: complex|Expression optimization: A girl in a floral skirt is playing with a gray rabbit on the grass, and there is no one else|Multi-agent logical relationship analysis: -AND: <A girl in a floral skirt is playing on the grass, a gray rabbit is on the grass>, -NOT: <other people>"
    "\nuser:Grandma was walking in Pingyao Ancient City during Cold Dew in 2023"
    "\nassistant:Time: Cold Dew 2023, Location: Pingyao, Person: grandma|Search intent: simple|Expression optimization: An old person is walking in the ancient city|Multi-agent logical relationship analysis: none"
    "\nuser:Enable smart screen rotation"
    "\nassistant:|Time: none, Location: none, Person: none|Search intent: none|Expression optimization: none|Multi-agent logical relationship analysis: none"
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_path)
# Manually set pad_token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Load model
model = AutoModelForCausalLM.from_pretrained(model_path, device_map="auto", torch_dtype=torch.bfloat16)
# config = PeftConfig.from_pretrained(lora_path)
# Load lora weights
# model = PeftModel.from_pretrained(model, model_id=lora_path, config=config)
model.eval()  # Set model to evaluation mode

# Read txt file
with open(input_file, 'r', encoding='utf-8') as file:
    prompts = file.readlines()

results = []
# Add progress bar to the loop using tqdm
for prompt in tqdm(prompts, desc="Generating responses", unit="items", leave=True):
    prompt = prompt.strip()  # Remove newline characters
    messages = [
        {
            "role": "system",
            "content": system_content
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    model_inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True).to('cuda')

    generated_ids = model.generate(
        input_ids=model_inputs.input_ids,
        attention_mask=model_inputs.attention_mask,  # Pass attention mask
        max_new_tokens=1024,
        do_sample=True,  # Enable sampling mode
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        num_beams=5,  # Use beam search to improve generation quality
        early_stopping=True  # Enable early stopping
    )
    generated_ids = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # Process possible extra input content, extract from the last occurrence of "Time:"
    start_index = generated_ids.rfind("Time:")
    if start_index != -1:
        response = generated_ids[start_index:]
    # Remove possible <｜end▁of▁sentence｜> and content after it
    end_index = response.rfind("<｜end▁of▁sentence｜>")
    if end_index != -1:
        response = response[:end_index]
      
    # Remove extra newlines and "Assistant: "
    response = response.replace("\n", "").replace("Assistant:", "")

    result = {
        "input": prompt,
        "output": response
    }
    results.append(result)

# Save as JSON file
with open(output_file, 'w', encoding='utf-8') as json_file:
    json.dump(results, json_file, ensure_ascii=False, indent=4)

print(f"Results saved to {output_file}")