import os
import json
import lmdb
import base64
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_lmdb', 
                        type=str,
                        required=True,
                        help='Path to save image lmdb')
    parser.add_argument('--text_lmdb', 
                        type=str,
                        required=True,
                        help='Path to text lmdb')
    parser.add_argument('--jsonl_file', 
                        type=str,
                        required=True,
                        help='Path to text-images pairs jsonl file')
    parser.add_argument('--image_folder', 
                        type=str,
                        required=True,
                        help='Path to image folder')
    return parser.parse_args()

def main():
    args = parse_args()
    image_lmdb = args.image_lmdb
    text_lmdb = args.text_lmdb
    jsonl_file = args.jsonl_file
    image_folder = args.image_folder
    
    # Batch submission size
    BATCH_SIZE = 1000
    image_count = 0
    text_count = 0
    
    # Create LMDB databases
    print("Creating LMDB databases...")
    image_env = None
    text_env = None
    
    try:
        image_env = lmdb.open(image_lmdb, map_size=1099511627776)  # 1TB
        text_env = lmdb.open(text_lmdb, map_size=1099511627776)  # 1TB
        
        # Process text
        print("Starting to process text...")
        with text_env.begin(write=True) as text_txn:
            with open(jsonl_file, 'r') as f:
                for line in f:
                    data = json.loads(line)
                    image_id = str(data['image_id'])
                    caption = data['caption']

                    # Confirm image exists
                    image_path = os.path.join(image_folder, f'{image_id}.jpg')
                    if os.path.exists(image_path):
                        # Save image_id and caption to text LMDB database
                        text_txn.put(image_id.encode(), caption.encode())
                        text_count += 1

                        if text_count % BATCH_SIZE == 0:
                            print(f"Processed {text_count} captions")
                    else:
                        print(f"Image does not exist: {image_path}")
        
        # Process all images
        print("Starting to process all images...")
        with image_env.begin(write=True) as image_txn:
            for filename in os.listdir(image_folder):
                if filename.endswith('.jpg'):
                    image_id = os.path.splitext(filename)[0]
                    image_path = os.path.join(image_folder, filename)
                    
                    # Read image and convert to Base64 format
                    with open(image_path, 'rb') as img_file:
                        image_bytes = img_file.read()
                        base64_bytes = base64.b64encode(image_bytes)
                        base64_string = base64_bytes.decode('utf-8')
                        final_bytes = base64_string.encode('utf-8')

                    # Save image to image LMDB database
                    image_txn.put(image_id.encode(), final_bytes)
                    image_count += 1
                    
                    if image_count % BATCH_SIZE == 0:
                        print(f"Processed {image_count} images")
        
        # Save total number of records
        with image_env.begin(write=True) as txn:
            txn.put('num_images'.encode(), str(image_count).encode())
            
        with text_env.begin(write=True) as txn:
            txn.put('num_texts'.encode(), str(text_count).encode())

        print(f"Processing completed, total {image_count} images, {text_count} texts")

    except Exception as e:
        print(f"Error occurred: {e}")
        raise
    finally:
        # Close databases
        if image_env:
            image_env.close()
        if text_env:
            text_env.close()

if __name__ == "__main__":
    main()