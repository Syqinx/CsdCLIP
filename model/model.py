from extract_features import extract_features
from retrieve_threshold import retrieve_threshold
from retrieve_composed import retrieve_composed
from evaluation import evaluate
import argparse
import os

# hyperparameters: determined by ./test/test_threshold.py
used_thresholds = {
    'clip': {
        'RN50': [0.15],
        'ViT-B/16': [0.19],
        'ViT-L/14': [0.15]
    },
    'cnclip': {
        'ViT-B/16': [0.37],
        'ViT-T/14': [0.22]
    },
    'longclip': {
        'ViT-B/16': [0.22]
    },
    'fgclip': {
        'ViT-B/16': [0.28]
    }
}

project_root = os.environ.get('PROJECT_ROOT')
assert project_root is not None, "PROJECT_ROOT environment variable must be set"

def parse_args():
    parser = argparse.ArgumentParser(description='Composed image retrieval pipeline')
    
    parser.add_argument('--model_name', 
                        type=str, 
                        default='clip',
                        choices=['clip', 'cnclip', 'longclip', 'fgclip'],
                        help='Model name to use for retrieval')
    parser.add_argument('--model_scale', 
                        type=str, 
                        default='ViT-B/16',
                        choices=['RN50', 'ViT-B/16', 'ViT-L/14'],
                        help='Model scale')
    parser.add_argument('--dataset_path', 
                        type=str, 
                        default=f'{project_root}/data/tigr100k',
                        help='Path to the dataset')
    parser.add_argument('--gpu', 
                        type=int, 
                        default=0,
                        help='GPU device ID to use')
    parser.add_argument('--num_res', 
                        type=int, 
                        default=10,
                        help='Number of results to retrieve')
    parser.add_argument('--thresholds', 
                        type=float, 
                        nargs='+',
                        default=None,
                        help='Custom thresholds to use (if not provided, will use predefined thresholds)')
    
    return parser.parse_args()

def main():
    args = parse_args()

    model_name = args.model_name
    model_scale = args.model_scale
    # Use custom thresholds if provided, otherwise use predefined ones
    if args.thresholds is not None:
        thresholds = args.thresholds
    else:
        # Check if the model and scale combination exists in predefined thresholds
        if model_name in used_thresholds and model_scale in used_thresholds[model_name]:
            thresholds = used_thresholds[args.model_name][args.model_scale]
        else:
            raise ValueError(f"No predefined thresholds for {model_name} with {model_scale}. "
                           f"Please provide custom thresholds using --thresholds")
        
    if model_name == 'cnclip':
        model_scale = model_scale.replace('/', '-')
    dataset_path = args.dataset_path
    gpu = args.gpu
    num_res = args.num_res
    
    print(f"Running pipeline with:")
    print(f"  Model: {model_name}")
    print(f"  Scale: {model_scale}")
    print(f"  Data path: {dataset_path}")
    print(f"  GPU: {gpu}")
    print(f"  Number of results: {num_res}")
    print(f"  Thresholds: {thresholds}")

    extract_features(model_name=model_name, model_scale=model_scale, dataset_path=dataset_path, gpu=gpu)
    retrieve_threshold(model_name=model_name, model_scale=model_scale, dataset_path=dataset_path, gpu=gpu)
    retrieve_composed(model_name=model_name, model_scale=model_scale, dataset_path=dataset_path, thresholds=thresholds, gpu=gpu)
    evaluate(thresholds=thresholds, model_name=model_name, model_scale=model_scale, dataset_path=dataset_path, gpu=gpu, num_res=num_res)

if __name__ == "__main__":
    main()