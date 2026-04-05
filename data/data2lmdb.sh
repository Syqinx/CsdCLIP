#!/bin/bash
# Make sure you have all the dependencies installed before running the bash script, and replace any parameters in the script with actual values

IMAGE_LMDB="Please replace it with your actual path"
TEXT_LMDB="Please replace it with your actual path"
JSONL_FILE="Please replace it with your actual path"
IMAGE_FOLDER="Please replace it with your actual path"

python data2lmdb.py \
    --image_lmdb "$IMAGE_LMDB" \
    --text_lmdb "$TEXT_LMDB" \
    --jsonl_file "$JSONL_FILE" \
    --image_folder "$IMAGE_FOLDER"