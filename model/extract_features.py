import torch
from utils import get_pretrained_model, get_txt_feat, extract_all_imgs_feats
from tqdm import tqdm
import json
import os
import time

project_root = os.environ.get('PROJECT_ROOT')
assert project_root is not None, "PROJECT_ROOT environment variable must be set"

def extract_features(model_name = 'clip', model_scale = "ViT-B/16", dataset_path = f'{project_root}/data/tigr100k', gpu = 0):
    print(f"Extracting features at {time.strftime('%m-%d %H:%M:%S', time.localtime())}: {model_name} | {model_scale}")
    lang = 'zh' if model_name == 'cnclip' else 'en'
    features_dir = f'{dataset_path}/features'
    dataset_name = dataset_path.split('/')[-1]
    texts_jsonl_path = f'{dataset_path}/{lang}_{dataset_name}.jsonl'
    model_scale_safe = model_scale.replace('/', '-')
    text_yuan_feat_output_path = f"{features_dir}/txt_feat_{model_name}_{model_scale_safe}_yuan.jsonl"
    text_youhua_feat_output_path = f"{features_dir}/txt_feat_{model_name}_{model_scale_safe}_youhua.jsonl"
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"  # device setting
    images_lmdb_path = f'{dataset_path}/lmdb/imgs'
    image_feat_output_path = f"{features_dir}/img_feat_{model_name}_{model_scale_safe}.jsonl"

    yuan_exists = os.path.exists(text_yuan_feat_output_path)
    youhua_exists = os.path.exists(text_youhua_feat_output_path)
    image_exists = os.path.exists(image_feat_output_path)
    print(f"Checking existing files:")
    print(f"  Yuan features: {'✓' if yuan_exists else '✗'} {text_yuan_feat_output_path}")
    print(f"  Youhua features: {'✓' if youhua_exists else '✗'} {text_youhua_feat_output_path}")
    print(f"  Image features: {'✓' if image_exists else '✗'} {image_feat_output_path}")

    if yuan_exists and youhua_exists and image_exists:
        print("All feature files already exist, skipping extraction.")
        return

    print('Loading model...')
    model, preprocess, tokenizer = get_pretrained_model(gpu, model_name, model_scale)
    
    if not yuan_exists or not youhua_exists:
        print('Extracting text features...')
        os.makedirs(features_dir, exist_ok=True)
        write_cnt_pairs = 0
        with open(texts_jsonl_path, 'r') as f_texts, open(text_yuan_feat_output_path, "w") as fout_yuan, open(text_youhua_feat_output_path, "w") as fout_youhua:
            for line_idx, line_txt in enumerate(tqdm(f_texts), 1):
                obj = json.loads(line_txt.strip())
                text_id = obj['text_id']
                # print('text:', obj['text'])
                text_yuan = obj['text'].split('|')[0].strip()
                ch_colon = ':' if lang == 'en' else '：'
                text_youhua = obj['text'].split('|')[3].split(ch_colon)[1].strip()
                
                text_yuan_feature = get_txt_feat(text_yuan, model_name, model, tokenizer, gpu)
                text_youhua_feature = get_txt_feat(text_youhua, model_name, model, tokenizer, gpu)

                fout_yuan.write("{}\n".format(json.dumps({"text_id": text_id, "feature": text_yuan_feature})))
                fout_youhua.write("{}\n".format(json.dumps({"text_id": text_id, "feature": text_youhua_feature})))
                write_cnt_pairs += 1
        print('{} text_yuan features are stored in {}'.format(write_cnt_pairs, text_yuan_feat_output_path))
        print('{} text_youhua features are stored in {}'.format(write_cnt_pairs, text_youhua_feat_output_path))
    
    if not image_exists:
        print('extracting image features...')
        extract_all_imgs_feats(model_name, model, preprocess, images_lmdb_path, image_feat_output_path, gpu)
        print('finish image features')