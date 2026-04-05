#!/bin/bash
# Make sure you have all the dependencies installed before running the bash script, and replace any parameters in the script with actual values

MODEL_PATH="Please replace it with your actual path"
LORA_PATH="Please replace it with your actual path"
INPUT_FILE="Please replace it with your actual path"
OUTPUT_FILE="Please replace it with your actual path"

python reason.py \
  --model_path "$MODEL_PATH" \
  --lora_path  "$LORA_PATH" \
  --input_file "$INPUT_FILE" \
  --output_file "$OUTPUT_FILE"