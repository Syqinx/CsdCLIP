from utils import get_pretrained_model, parse_logic_text, get_txt_feat, extract_retrieve_imgs_feats
import json
import torch
import time
import re
import numpy as np
import math
import lmdb
import os

# gpu = 0
# model_name = 'clip'
# model_scale = "ViT-B/16"
# dataset_path = './data'
# thresholds = [0.37]
# features_dir = './features'

project_root = os.environ.get('PROJECT_ROOT')
assert project_root is not None, "PROJECT_ROOT environment variable must be set"
def retrieve_composed(model_name = 'clip', model_scale = "ViT-B/16", dataset_path = f'{project_root}/data/tigr100k', thresholds = [0.19], gpu = 0):
    print(f"Starting composed search at {time.strftime('%m-%d %H:%M:%S', time.localtime())}: {model_name} | {model_scale} | thresholds={thresholds}")
    features_dir = f'{dataset_path}/features'
    os.makedirs(features_dir, exist_ok=True)
    os.makedirs(f'{features_dir}/scores', exist_ok=True)
    os.makedirs(f'{features_dir}/mid_feats', exist_ok=True)

    thresholds_to_process = []
    model_scale_safe = model_scale.replace('/', '-')
    for threshold in thresholds:
        final_result_path = f'{features_dir}/scores/scores_{model_name}_{model_scale_safe}_composed_retrieve_thres{threshold}.jsonl'
        if os.path.exists(final_result_path):
            print(f"✓ Composed retrieval results already exist for threshold {threshold}: {final_result_path}")
        else:
            print(f"✗ Need to process threshold {threshold}")
            thresholds_to_process.append(threshold)
    
    if not thresholds_to_process:
        print("All composed retrieval results already exist, skipping composed search.")
        return


    device = f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu'
    images_lmdb_path = f'{dataset_path}/lmdb/imgs'
    lang = 'zh' if model_name == 'cnclip' else 'en'
    dataset_name = dataset_path.split('/')[-1]
    texts_jsonl_path = f'{dataset_path}/{lang}_{dataset_name}.jsonl'
    if not os.path.exists(texts_jsonl_path):
        raise FileNotFoundError(f"Required input file not found: {texts_jsonl_path}")

    print("Loading model and opening LMDB...")
    model, preprocess, tokenizer = get_pretrained_model(gpu, model_name=model_name, model_scale=model_scale)
    imgs_env = lmdb.open(images_lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    imgs_txn = imgs_env.begin(buffers=True)

    for threshold in thresholds_to_process:
        print('Begin compositional retrieval: claude threshold =', threshold)
        results = []
        # Store paths and content of all intermediate files
        intermediate_files = []

        with open(texts_jsonl_path, 'r') as f_zong:
            for line_idx, line_zong in enumerate(f_zong, 1):
                if line_idx % 10 == 0:
                    print(f"Processing text {line_idx} at {time.strftime('%m-%d %H:%M:%S', time.localtime())}")
                obj = json.loads(line_zong.strip())
                text_id = obj['text_id']
                chaifens_str = obj['text'].split('|')[4]
                chaifens_dict = parse_logic_text(model_name, chaifens_str)
                
                and_final_path = None
                not_final_path = None
                # Get and cache initial retrieval results
                retrieve_youhua_path = f'{features_dir}/scores/scores_{model_name}_{model_scale_safe}_youhua.jsonl'
                ori_retrieve_imgs_ids, ori_retrieve_imgs_feats = extract_retrieve_imgs_feats(text_id, retrieve_youhua_path, model_name, preprocess, model, imgs_txn, gpu)

                # Use memory variables instead of file reading
                current_imgs_ids = ori_retrieve_imgs_ids.copy()
                current_imgs_feats = ori_retrieve_imgs_feats.copy() if ori_retrieve_imgs_feats else []

                # AND operations
                for chaifen_idx, chaifen_and in enumerate(chaifens_dict['AND'], 1):
                    text_feat = get_txt_feat(chaifen_and, model_name, model, tokenizer, gpu)
                    # Use data in memory, no longer call extract_retrieve_imgs_feats
                    if not current_imgs_feats: 
                        and_final_path = ''
                        break
                    image_feats_array = np.array(current_imgs_feats, dtype=np.float32)

                    score_tuples = []
                    text_feat_tensor = torch.tensor([text_feat], dtype=torch.float).to(device)
                    img_feats_tensor = torch.from_numpy(image_feats_array).to(device)
                    batch_scores = text_feat_tensor @ img_feats_tensor.t()
                    for image_id, score in zip(current_imgs_ids, batch_scores.squeeze(0).tolist()):
                        score_tuples.append((image_id, score))
                    
                    filtered_predictions = [(image_id, score) for image_id, score in score_tuples if score >= threshold]
                    # print(f'Split {chaifen_idx}: {chaifen_and}, Retrieved images count: {len(filtered_predictions)}')

                    # Save intermediate file paths and content to memory
                    retrieve_mid_path = f'{features_dir}/mid_feats/scores_{model_name}_{model_scale_safe}_text{line_idx}_step{chaifen_idx}_thres{threshold}.jsonl'
                    intermediate_content = {"text_id": text_id, "image_ids": [entry[0] for entry in filtered_predictions]}
                    intermediate_files.append((retrieve_mid_path, intermediate_content))

                    # Update data in memory instead of reading from files
                    filtered_img_ids = [entry[0] for entry in filtered_predictions]
                    
                    # Create mapping from filtered image IDs to indices
                    filtered_img_set = set(filtered_img_ids)
                    new_imgs_ids = []
                    new_imgs_feats = []
                    
                    for i, img_id in enumerate(current_imgs_ids):
                        if img_id in filtered_img_set:
                            new_imgs_ids.append(img_id)
                            new_imgs_feats.append(current_imgs_feats[i])
                    
                    # Update current data
                    current_imgs_ids = new_imgs_ids
                    current_imgs_feats = new_imgs_feats
                    
                    and_final_path = retrieve_mid_path

                # After AND loop, save final AND results
                and_final_imgs_ids = current_imgs_ids.copy() if and_final_path else []

                # NOT operations
                for chaifen_not_idx, chaifen_not in enumerate(chaifens_dict['NOT'], chaifen_idx+1):
                    text_feat = get_txt_feat(chaifen_not, model_name, model, tokenizer, gpu)
                    
                    # Use data in memory
                    if not current_imgs_feats: 
                        not_final_path = ''
                        break
                    image_feats_array = np.array(current_imgs_feats, dtype=np.float32)
                    
                    score_tuples = []
                    text_feat_tensor = torch.tensor([text_feat], dtype=torch.float).to(device)
                    img_feats_tensor = torch.from_numpy(image_feats_array).to(device)
                    batch_scores = text_feat_tensor @ img_feats_tensor.t()
                    for image_id, score in zip(current_imgs_ids, batch_scores.squeeze(0).tolist()):
                        score_tuples.append((image_id, score))
                    
                    filtered_predictions = [(image_id, score) for image_id, score in score_tuples if score >= threshold]
                    sorted_predictions = sorted(filtered_predictions, key=lambda x:x[1], reverse=True)
                    # print(f'Split {chaifen_not_idx}: {chaifen_not}, Retrieved images count: {len(sorted_predictions)}')
                    
                    # Save intermediate file paths and content to memory
                    retrieve_mid_path = f'{features_dir}/mid_feats/scores_{model_name}_{model_scale_safe}_text{line_idx}_mid{chaifen_not_idx}_thres{threshold}.jsonl'
                    intermediate_content = {"text_id": text_id, "image_ids": [entry[0] for entry in sorted_predictions]}
                    intermediate_files.append((retrieve_mid_path, intermediate_content))

                    # Update data in memory
                    sorted_img_ids = [entry[0] for entry in sorted_predictions]
                    
                    # Update current data (maintain sorting)
                    current_imgs_ids = sorted_img_ids
                    # Rearrange features to match sorted image IDs
                    img_id_to_feat = {img_id: feat for img_id, feat in zip(current_imgs_ids, current_imgs_feats)}
                    current_imgs_feats = [img_id_to_feat[img_id] for img_id in sorted_img_ids if img_id in img_id_to_feat]
                    
                    not_final_path = retrieve_mid_path

                # After NOT loop, save final NOT results  
                not_final_imgs_ids = current_imgs_ids.copy() if not_final_path and chaifens_dict['NOT'] else []

                # Calculate final results
                and_image_ids = and_final_imgs_ids
                not_image_ids = not_final_imgs_ids

                not_image_set = set(not_image_ids)
                final_image_ids = [img_id for img_id in and_image_ids if (img_id not in not_image_set)]
                
                num_res = 10
                if len(final_image_ids) > 10:
                    final_image_ids = final_image_ids[:10]
                else:
                    final_image_ids = ori_retrieve_imgs_ids[:10]
                
                # print(f"Text{line_idx} {text_id}: and-not={len(final_image_ids)} imgs")

                results.append({"text_id": text_id, "image_ids": final_image_ids})
                # print(f"Text{line_idx} {text_id}: AND={len(and_image_ids)} imgs, NOT={len(not_image_ids)} imgs, Final={len(final_image_ids)} imgs")

            # Write all intermediate files at once
            print(f"Starting to write {len(intermediate_files)} intermediate files...")
            for file_path, content in intermediate_files:
                with open(file_path, 'w') as fout:
                    fout.write("{}\n".format(json.dumps(content)))
            print("All intermediate files written successfully")

            # Write final results
            final_result_path = f'{features_dir}/scores/scores_{model_name}_{model_scale_safe}_composed_retrieve_thres{threshold}.jsonl'
            with open(final_result_path, 'w') as fout:
                for result in results:
                    fout.write("{}\n".format(json.dumps(result)))
            print(f"Processing completed at {time.strftime('%m-%d %H:%M:%S', time.localtime())}, processed {len(results)} texts in total, results written to {final_result_path}")
