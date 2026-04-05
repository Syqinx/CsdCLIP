import json
import numpy as np
from tqdm import tqdm
import torch
import os
import time


project_root = os.environ.get('PROJECT_ROOT')
assert project_root is not None, "PROJECT_ROOT environment variable must be set"
def retrieve_threshold(model_name='clip', model_scale = "ViT-B/16", dataset_path = f'{project_root}/data/tigr100k', eval_batch_size = 500, gpu = 0):
    print(f"Begin threshold retrieval at {time.strftime('%m-%d %H:%M:%S', time.localtime())}: {model_name} | {model_scale}")

    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"  #device setting
    features_dir = f'{dataset_path}/features'
    os.makedirs(features_dir, exist_ok=True)
    os.makedirs(f'{features_dir}/scores', exist_ok=True)
    # dataset_name = dataset_path.split('/')[-1]

    model_scale_safe = model_scale.replace('/', '-')
    youhua_output = f'{features_dir}/scores/scores_{model_name}_{model_scale_safe}_youhua.jsonl'
    yuan_output = f'{features_dir}/scores/scores_{model_name}_{model_scale_safe}_yuan.jsonl'
    youhua_exists = os.path.exists(youhua_output)
    yuan_exists = os.path.exists(yuan_output)
    print(f"Checking existing score files:")
    print(f"  Youhua scores: {'✓' if youhua_exists else '✗'} {youhua_output}")
    print(f"  Yuan scores: {'✓' if yuan_exists else '✗'} {yuan_output}")

    if youhua_exists and yuan_exists:
        print("All score files already exist, skipping threshold retrieval.")
        return

    # Load all image ids and features
    imgs_feats_path = f'{features_dir}/img_feat_{model_name}_{model_scale_safe}.jsonl'  #images features saving path
    if not os.path.exists(imgs_feats_path):
        raise FileNotFoundError(f"Image features file not found: {imgs_feats_path}")

    image_ids = []
    image_feats = []
    with open(imgs_feats_path, "r") as fin:
        for line_idx, line in enumerate(tqdm(fin), 1):
            try:
                obj = json.loads(line.strip()) 
                if not obj:
                    print(f'jump {line_idx} lines')
                    continue
                
                image_ids.append(obj['image_id']) 
                image_feats.append(obj['feature'])
            except Exception as e:
                print(f"Error at line {line_idx}: {e}")
    image_feats_array = np.array(image_feats, dtype=np.float32)
    print("Finished loading image features.")

    # optimization and original text retrieval
    for YOUHUA in [True, False]:  # Whether to use optimized text
        youhua = 'youhua' if YOUHUA else 'yuan'
        if YOUHUA and youhua_exists:
            print(f"Skipping retrieval for {youhua} as it already exists.")
            continue
        if not YOUHUA and yuan_exists:
            print(f"Skipping retrieval for {youhua} as it already exists.")
            continue
        
        txt_feats_path = f'{features_dir}/txt_feat_{model_name}_{model_scale_safe}_{youhua}.jsonl'
        output = f'{features_dir}/scores/scores_{model_name}_{model_scale_safe}_{youhua}.jsonl'

        with open(output, "w") as fout, open(txt_feats_path, "r") as fin:
            for line_idx, line in enumerate(tqdm(fin)):
                obj = json.loads(line.strip())
                text_id, text_feat = obj['text_id'], obj['feature']
                score_tuples = []
                text_feat_tensor = torch.tensor([text_feat], dtype=torch.float).to(device) # [1, feature_dim]
                
                # Calculate the inner product of one text feature and all image features
                idx = 0
                while idx < len(image_ids):
                    img_feats_tensor = torch.from_numpy(image_feats_array[idx : min(idx + eval_batch_size, len(image_ids))]).to(device) # [batch_size, feature_dim]
                    batch_scores = text_feat_tensor @ img_feats_tensor.t() # [1, batch_size]
                    for image_id, score in zip(image_ids[idx : min(idx + eval_batch_size, len(image_ids))], batch_scores.squeeze(0).tolist()):
                        score_tuples.append((image_id, score))
                    idx += eval_batch_size
                
                num_res = 50
                sorted_predictions = sorted(score_tuples, key=lambda x:x[1], reverse=True)[:num_res]
                # print('len(sorted_predictions)', len(sorted_predictions))
                assert len(sorted_predictions) == num_res

                fout.write("{}\n".format(json.dumps({"text_id": text_id, "image_ids": [entry[0] for entry in sorted_predictions]})))
                # output: {"text_id": text_id, "image_ids": [...]}