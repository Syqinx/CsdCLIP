import json
import os
import torch
import json
import re
import base64
from io import BytesIO
from PIL import Image
import lmdb
from tqdm import tqdm
import sys

project_root = os.environ.get('PROJECT_ROOT')
assert project_root is not None, "PROJECT_ROOT environment variable must be set"

def get_pretrained_model(gpu, model_name, model_scale):
    if model_name == 'clip':
        return get_pretrained_model_clip(gpu, model_scale)
    elif model_name == 'cnclip':
        return get_pretrained_model_cnclip(gpu, model_scale)
    elif model_name == 'longclip':
        return get_pretrained_model_long(gpu, model_scale)
    elif model_name == 'fgclip':
        return get_pretrained_model_fg(gpu, model_scale)
    else:
        raise ValueError("Unsupported model name. Use 'clip', 'cnclip', 'longclip' or 'fgclip', or add a new model in get_pretrained_model function.")
    
def get_pretrained_model_cnclip(gpu, model_scale):
    '''
    Get CN-CLIP's pre-trained model. Codes are adapted from https://github.com/OFA-Sys/Chinese-CLIP.git.
    gpu: The GPU device number to use, e.g., 0.
    model_scale: The model scale to use, available: ['ViT-B-16', 'ViT-L-14', 'ViT-L-14-336', 'ViT-H-14', 'RN50']
    '''
    import cn_clip.clip as clip
    from cn_clip.clip import load_from_name

    # Set the GPU device
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu" 
    
    # Load the model
    model, preprocess = load_from_name(model_scale, device=device, download_root=f'{project_root}/checkpoints/')
    model.eval()

    return model, preprocess, None

def get_pretrained_model_clip(gpu, model_scale):
    '''Get CLIP's pre-trained model.
    model_scale: available——['RN50', 'RN101', 'RN50x4', 'RN50x16', 'RN50x64', 'ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px']
    '''
    import clip
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu" 
    model, preprocess = clip.load(model_scale, device=device)
    model.eval()
    return model, preprocess, None

def get_pretrained_model_long(gpu, model_scale):
    # import importlib.util
    # spec = importlib.util.spec_from_file_location("longclip", f"{project_root}/Long-CLIP/model/longclip.py")
    # longclip = importlib.util.module_from_spec(spec)
    # spec.loader.exec_module(longclip)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from LongCLIP.model import longclip
    pretrained_weights = {
        'ViT-B/16': f'{project_root}/LongCLIP/checkpoints/longclip-B.pt',
        'ViT-L/14': f'{project_root}/LongCLIP/checkpoints/longclip-L.pt'
    }
    model_path = pretrained_weights.get(model_scale)
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu" 
    
    model, preprocess = longclip.load(model_path, device=device)
    model.eval()
    return model, preprocess, None

def get_pretrained_model_fg(gpu, model_scale):
    from transformers import (
        AutoImageProcessor,
        AutoTokenizer,
        AutoModelForCausalLM,
    )
    '''model_name: qihoo360/fg-clip-base'''
    pretrained_model = {
        'ViT-B/16': 'qihoo360/fg-clip-base',
        'ViT-L/14': 'qihoo360/fg-clip-large'
    }
    model_name = pretrained_model[model_scale]
    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu" 
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    return model, image_processor.preprocess, tokenizer

# def _convert_to_rgb(image):
#     return image.convert('RGB')
# from torchvision.transforms import Compose, Resize, ToTensor, Normalize, InterpolationMode
# def _build_transform(resolution):
#     normalize = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
#     return Compose([
#             Resize((resolution, resolution), interpolation=InterpolationMode.BICUBIC),
#             _convert_to_rgb,
#             ToTensor(),
#             normalize,
#         ])
    
def extract_retrieve_imgs_feats(text_id, retrieve_qian_path, model_name, preprocess, model, imgs_txn, gpu=0):
    '''Obtain the ids and feature vectors of all recalled images of the text with the specified text_id using CLIP/CN-CLIP/Long-CLIP/FG-CLIP'''
    
    device = f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu'
    assert model_name in ['clip', 'cnclip', 'longclip', 'fgclip'], "model_name must be clip or cnclip or longclip or fgclip, or add a new model in extract_retrieve_imgs_feats function."
    # if model_name == 'cnclip':
    #     resolution = preprocess["image_resolution"]
    #     preprocess = _build_transform(resolution)
    
    image_ids = []
    image_features = []
    with open(retrieve_qian_path, 'r') as f:
        model.eval()
        with torch.no_grad():
            for line_idx, line in enumerate(f):
                obj_retrieve = json.loads(line.strip())
                if text_id != obj_retrieve['text_id']: continue
                
                for retrieve_img_id in obj_retrieve['image_ids']:
                    image_b64 = imgs_txn.get("{}".format(retrieve_img_id).encode('utf-8')).tobytes()
                    image_b64 = image_b64.decode(encoding="utf8", errors="ignore")
                    image = Image.open(BytesIO(base64.urlsafe_b64decode(image_b64)))
                    if model_name == 'fgclip':
                        image = preprocess(images=image, return_tensors='pt')['pixel_values'].to(device)
                    else:
                        image = preprocess(image).unsqueeze(0).to(device)  ##

                    image_ids.append(retrieve_img_id)
                    if model_name == 'fgclip':
                        image_feature = model.get_image_features(image)
                    else:
                        image_feature = model.encode_image(image)
                    image_feature /= image_feature.norm(dim=-1, keepdim=True)
                    # print(image_feature.shape)
                    image_feature = image_feature.squeeze(0)
                    image_feature = image_feature.tolist()
                    image_features.append(image_feature)
                return image_ids, image_features

def extract_all_imgs_feats(model_name, model, preprocess, images_lmdb_path, image_feat_output_path, gpu=0):
    device = f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu'
    imgs_env = lmdb.open(images_lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
    imgs_txn = imgs_env.begin(buffers=True)
    imgs_cursor = imgs_txn.cursor()
    write_cnt_imgs = 0
    with open(image_feat_output_path, "w") as fout:
        model.eval()
        with torch.no_grad():
            for image_id, image_b64 in tqdm(imgs_cursor):
                if image_id == b'num_images': continue
                image_id = image_id.tobytes().decode('utf-8', errors="ignore")
                image_b64 = image_b64.tobytes().decode(encoding="utf8", errors="ignore")
                image = Image.open(BytesIO(base64.urlsafe_b64decode(image_b64)))  # already resized
                if model_name == 'fgclip':
                    image = preprocess(images=image, return_tensors='pt')['pixel_values'].to(device)
                    image_feature = model.get_image_features(image)
                else:    
                    image = preprocess(image).unsqueeze(0).to(device)  # [C,H,W] -> [1,C,H,W]
                    image_feature = model.encode_image(image)
                image_feature /= image_feature.norm(dim=-1, keepdim=True)
                image_feature = image_feature.squeeze(0)
                image_feature = image_feature.tolist()
                fout.write("{}\n".format(json.dumps({"image_id": image_id, "feature": image_feature})))
                write_cnt_imgs += 1
    print('{} image features are stored in {}'.format(write_cnt_imgs, image_feat_output_path))

def parse_logic_text(model_name, text):
    '''Converts the AND/NOT logical clause of text into a dictionary object'''
    ch_split = '，' if model_name == 'cnclip' else ','
    ch_none = '无' if model_name == 'cnclip' else 'none'
    
    result = {
        "AND": [],
        "NOT": []
    }
    # Match AND part：-AND：<...>
    and_pattern = r'-AND: <(.*?)>'
    and_match = re.search(and_pattern, text)
    if and_match:
        and_content = and_match.group(1)
        result["AND"] = [item.strip() for item in and_content.split(ch_split)]
    # Match NOT part：-NOT：<...> or -NOT：无
    not_pattern = r'-NOT: (?:<(.*?)>|无)'
    not_match = re.search(not_pattern, text)
    if not_match and not_match.group(1):
        not_content = not_match.group(1)
        result["NOT"] = [item.strip() for item in not_content.split(ch_split)]
    return result

def get_txt_feat(text, model_name, model, tokenizer=None, gpu=0):
    '''Calculate and return the vector of text using CN-CLIP'''

    assert model_name in ['clip', 'cnclip', 'longclip', 'fgclip'], "model_name must be clip or cnclip or longclip or fgclip, or add a new model in get_txt_feat function."
    def _preprocess_text(text):
        text = text.lower().replace("“", "\"").replace("”", "\"")
        return text
    device = f'cuda:{gpu}' if torch.cuda.is_available() else 'cpu'
    max_txt_length = 52 if model_name == 'cnclip' else 77
    
    if model_name == 'clip':
        from clip import tokenize
    elif model_name == 'cnclip':
        from cn_clip.clip import tokenize
    elif model_name == 'longclip':
        # import importlib.util
        # spec = importlib.util.spec_from_file_location("longclip", "Long-CLIP/model/longclip.py")
        # longclip = importlib.util.module_from_spec(spec)
        # spec.loader.exec_module(longclip)
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from LongCLIP.model import longclip
        tokenize = longclip.tokenize
    elif model_name == 'fgclip':
        tokenize = tokenizer
    else:
        raise ValueError("model_name must be clip or cnclip or longclip or fgclip, or add a new model in get_txt_feat_cnclip function.")
    
    model.eval()
    with torch.no_grad():
        if model_name == 'cnclip':
            text = _preprocess_text(str(text))
        
        if model_name == 'fgclip':
            text = torch.tensor(tokenizer([str(text)], max_length=77, padding='max_length', truncation=True).input_ids, dtype=torch.long, device=device)
        else:
            text = tokenize([str(text)]).to(device)

        if model_name == 'fgclip':
            text_feature = model.get_text_features(text, walk_short_pos=True)
        else:
            text_feature = model.encode_text(text)
        text_feature /= text_feature.norm(dim=-1, keepdim=True)
        text_feature = text_feature.squeeze(0)
        text_feature = text_feature.tolist()
    return text_feature