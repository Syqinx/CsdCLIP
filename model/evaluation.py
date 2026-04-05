import json
import time
import os

def compute_grp(imgs_retrieve, imgs_hr_ids, imgs_mr_ids):
    imgs_relevant_ids = []
    imgs_relevant_ids.extend(imgs_hr_ids)
    imgs_relevant_ids.extend(imgs_mr_ids)

    if len(imgs_retrieve) != 0:
        div = len(imgs_retrieve)
    else: div = 10
    # div = 10
    grp_hr = len(set(imgs_retrieve).intersection(imgs_hr_ids)) / div
    grp_mr = len(set(imgs_retrieve).intersection(imgs_mr_ids)) / div
    grp_ir = len(set(imgs_retrieve) - set(imgs_relevant_ids)) / div
    grp_relevant = len(set(imgs_retrieve).intersection(imgs_relevant_ids)) / div
    return grp_hr, grp_mr, grp_ir, grp_relevant

def compute_nipr_HR2nonHR(imgs_retrieve, imgs_hr_ids, imgs_mr_ids):
    """
    Calculate the NIPR value of HR relative to nonHR for a single query
    Args:
        imgs_retrieve: List of retrieved image IDs (sorted by relevance)
        imgs_hr_ids: List of correct image IDs (HR - Highly Relevant)
        imgs_mr_ids: List of similar image IDs (MR - Moderately Relevant)
    Returns:
        NIPR value (between 0-1, lower is better)
    """
    if not imgs_retrieve:
        return 0.0
    
    # Convert image IDs to sets for fast lookup
    hr_set = set(imgs_hr_ids)
    mr_set = set(imgs_mr_ids)
    
    # Count the number of each type of image in the retrieval results
    N_HR = 0  # Highly Relevant (correct images)
    
    # Assign type to each retrieval result
    image_types = []
    for img_id in imgs_retrieve:
        if img_id in hr_set:
            image_types.append('HR')
            N_HR += 1
        elif img_id in mr_set:
            image_types.append('MR')
        else:
            image_types.append('IR')
    
    # Special case handling: if no HR images, return 0
    if N_HR == 0:
        return 0.0
    
    # Calculate AIPP (Actual Improper Precedence Pairs) - using proportion
    AIPP = 0
    total_samples = len(imgs_retrieve)  # Total number of retrieved samples
    
    for i in range(len(image_types)):
        if image_types[i] == 'HR':
            # Calculate how many MR or IR images are before the current HR image
            improper_before = 0
            for j in range(i):
                if image_types[j] in ['MR', 'IR']:
                    improper_before += 1
            # Changed to proportion: number of negative samples before / total number of retrieved samples
            AIPP += improper_before / total_samples
    
    NIPR = (AIPP/N_HR)
    return NIPR

def compute_nipr_HR2MR(imgs_retrieve, imgs_hr_ids, imgs_mr_ids):
    """
    Calculate the NIPR value of HR relative to MR for a single query
    Args:
        imgs_retrieve: List of retrieved image IDs (sorted by relevance)
        imgs_hr_ids: List of correct image IDs (HR - Highly Relevant)
        imgs_mr_ids: List of similar image IDs (MR - Moderately Relevant)
    Returns:
        NIPR value (between 0-1, lower is better)
    """
    if not imgs_retrieve:
        return 0.0
    
    # Convert image IDs to sets for fast lookup
    hr_set = set(imgs_hr_ids)
    mr_set = set(imgs_mr_ids)
    
    # Count the number of each type of image in the retrieval results
    N_HR = 0  # Highly Relevant (correct images)
    
    # Assign type to each retrieval result
    image_types = []
    for img_id in imgs_retrieve:
        if img_id in hr_set:
            image_types.append('HR')
            N_HR += 1
        elif img_id in mr_set:
            image_types.append('MR')
        else:
            image_types.append('IR')
    
    # Special case handling: if no HR images, return 0
    if N_HR == 0:
        return 0.0
    
    # Calculate AIPP (Actual Improper Precedence Pairs) - using proportion
    AIPP = 0
    total_samples = len(imgs_retrieve)  # Total number of retrieved samples
    
    for i in range(len(image_types)):
        if image_types[i] == 'HR':
            # Calculate how many MR images are before the current HR image (only consider MR, not IR)
            improper_before = 0
            for j in range(i):
                if image_types[j] == 'MR':  # Only count MR
                    improper_before += 1
            # Changed to proportion: number of MR samples before / total number of retrieved samples
            AIPP += improper_before / total_samples
    
    # Calculate NIPR
    NIPR = AIPP / N_HR
    return NIPR

def compute_nipr_MR2IR(imgs_retrieve, imgs_hr_ids, imgs_mr_ids):
    """
    Calculate the NIPR value of MR relative to IR for a single query
    Args:
        imgs_retrieve: List of retrieved image IDs (sorted by relevance)
        imgs_hr_ids: List of correct image IDs (HR - Highly Relevant)
        imgs_mr_ids: List of similar image IDs (MR - Moderately Relevant)
    Returns:
        NIPR value (between 0-1, lower is better)
    """
    if not imgs_retrieve:
        return 0.0
    
    # Convert image IDs to sets for fast lookup
    hr_set = set(imgs_hr_ids)
    mr_set = set(imgs_mr_ids)
    
    # Count the number of each type of image in the retrieval results
    N_MR = 0  # Moderately Relevant (similar images)
    
    # Assign type to each retrieval result
    image_types = []
    for img_id in imgs_retrieve:
        if img_id in hr_set:
            image_types.append('HR')
        elif img_id in mr_set:
            image_types.append('MR')
            N_MR += 1
        else:
            image_types.append('IR')
    
    # Special case handling: if no MR images, return 0
    if N_MR == 0:
        return 0.0
    
    # Calculate AIPP (Actual Improper Precedence Pairs) - using proportion
    AIPP = 0
    total_samples = len(imgs_retrieve)  # Total number of retrieved samples
    
    for i in range(len(image_types)):
        if image_types[i] == 'MR':
            # Calculate how many IR images are before the current MR image (only consider IR, not HR)
            improper_before = 0
            for j in range(i):
                if image_types[j] == 'IR':  # Only count IR
                    improper_before += 1
            # Changed to proportion: number of IR samples before / total number of retrieved samples
            AIPP += improper_before / total_samples
    
    # Calculate NIPR
    NIPR = AIPP / N_MR
    return NIPR

def compute_grp_avg(output_path):
    grp_hr_composed = []
    grp_mr_composed = []
    grp_ir_composed = []
    grp_relevant_composed = []
    grp_hr_common = []
    grp_mr_common = []
    grp_ir_common = []
    grp_relevant_common = []
    
    # Add NIPR related lists
    nipr_hr2nonhr_composed = []
    nipr_hr2nonhr_common = []
    
    nipr_hr2mr_composed = []
    nipr_hr2mr_common = []
    
    nipr_mr2ir_composed = []
    nipr_mr2ir_common = []

    with open(output_path, 'r') as f:
        for line_idx, line in enumerate(f):
            obj = json.loads(line.strip())
            grp_hr_composed.append(obj['grp_hr_composed'])
            grp_mr_composed.append(obj['grp_mr_composed'])
            grp_ir_composed.append(obj['grp_ir_composed'])
            grp_relevant_composed.append(obj['grp_relevant_composed'])
            grp_hr_common.append(obj['grp_hr_common'])
            grp_mr_common.append(obj['grp_mr_common'])
            grp_ir_common.append(obj['grp_ir_common'])
            grp_relevant_common.append(obj['grp_relevant_common'])
            
            # Add NIPR values
            nipr_hr2nonhr_composed.append(obj['nipr_hr2nonhr_composed'])
            nipr_hr2nonhr_common.append(obj['nipr_hr2nonhr_common'])
            
            nipr_hr2mr_composed.append(obj['nipr_hr2mr_composed'])
            nipr_hr2mr_common.append(obj['nipr_hr2mr_common'])
            
            nipr_mr2ir_composed.append(obj['nipr_mr2ir_composed'])
            nipr_mr2ir_common.append(obj['nipr_mr2ir_common'])

        # Calculate averages
        grp_hr_composed_avg = sum(grp_hr_composed)/len(grp_hr_composed)
        grp_mr_composed_avg = sum(grp_mr_composed)/len(grp_mr_composed)
        grp_ir_composed_avg = sum(grp_ir_composed)/len(grp_ir_composed)
        grp_relevant_composed_avg = sum(grp_relevant_composed)/len(grp_relevant_composed)
        grp_hr_common_avg = sum(grp_hr_common)/len(grp_hr_common)
        grp_mr_common_avg = sum(grp_mr_common)/len(grp_mr_common)
        grp_ir_common_avg = sum(grp_ir_common)/len(grp_ir_common)
        grp_relevant_common_avg = sum(grp_relevant_common)/len(grp_relevant_common)
        
        # Calculate NIPR averages
        nipr_hr2nonhr_composed_avg = sum(nipr_hr2nonhr_composed)/len(nipr_hr2nonhr_composed)
        nipr_hr2nonhr_common_avg = sum(nipr_hr2nonhr_common)/len(nipr_hr2nonhr_common)
        
        nipr_hr2mr_composed_avg = sum(nipr_hr2mr_composed)/len(nipr_hr2mr_composed)
        nipr_hr2mr_common_avg = sum(nipr_hr2mr_common)/len(nipr_hr2mr_common)
        
        nipr_mr2ir_composed_avg = sum(nipr_mr2ir_composed)/len(nipr_mr2ir_composed)
        nipr_mr2ir_common_avg = sum(nipr_mr2ir_common)/len(nipr_mr2ir_common)
        
        return (grp_hr_composed_avg, grp_mr_composed_avg, grp_ir_composed_avg, grp_relevant_composed_avg, 
                grp_hr_common_avg, grp_mr_common_avg, grp_ir_common_avg, grp_relevant_common_avg,
                nipr_hr2nonhr_composed_avg, nipr_hr2nonhr_common_avg,
                nipr_hr2mr_composed_avg, nipr_hr2mr_common_avg,
                nipr_mr2ir_composed_avg, nipr_mr2ir_common_avg)
    
def func(threshold, model_name, model_scale, lang, dataset_path, num_res=10):
    feature_dir = f'{dataset_path}/features'
    dataset_name = dataset_path.split('/')[-1]
    model_scale_safe = model_scale.replace('/', '-')
    results_common_retrieve_path = f'{feature_dir}/scores/scores_{model_name}_{model_scale_safe}_yuan.jsonl'
    results_composed_retrieve_path = f'{feature_dir}/scores/scores_{model_name}_{model_scale_safe}_composed_retrieve_thres{threshold}.jsonl'   ##

    pairs_path = f'{dataset_path}/{lang}_{dataset_name}.jsonl'
    
    os.makedirs(f'{feature_dir}/results', exist_ok=True)
    output_path = f'{feature_dir}/results/result_{model_name}_{model_scale_safe}_retrieve{threshold}.txt'

    with open(results_composed_retrieve_path, 'r') as f_composed, open(results_common_retrieve_path, 'r') as f_common, open(pairs_path, 'r') as f_pairs, open(output_path, 'w') as f_out:
        # Get common retrieval results for each line of text
        for line_idx, (line_composed, line_common, line_pair) in enumerate(zip(f_composed, f_common, f_pairs)):

            # Get retrieved image sets
            # num = 10
            imgs_composed = json.loads(line_composed.strip())['image_ids']
            if len(imgs_composed) > num_res: imgs_composed = imgs_composed[:num_res]  
            imgs_common = json.loads(line_common.strip())['image_ids']
            if len(imgs_common) > num_res: imgs_common = imgs_common[:num_res]
            
            # Get correct and similar images for each line of text
            imgs_hr_ids = json.loads(line_pair.strip())['image_ids']
            imgs_mr_ids = json.loads(line_pair.strip())['image_xiangsi_ids']
            text_id = json.loads(line_common.strip())['text_id']
            
            # Calculate metrics for each retrieved image set
            grp_hr_composed, grp_mr_composed, grp_ir_composed, grp_relevant_composed = compute_grp(imgs_composed, imgs_hr_ids, imgs_mr_ids)
            grp_hr_common, grp_mr_common, grp_ir_common, grp_relevant_common = compute_grp(imgs_common, imgs_hr_ids, imgs_mr_ids)
            
            # Calculate three types of NIPR metrics
            nipr_hr2nonhr_composed = compute_nipr_HR2nonHR(imgs_composed, imgs_hr_ids, imgs_mr_ids)
            nipr_hr2nonhr_common = compute_nipr_HR2nonHR(imgs_common, imgs_hr_ids, imgs_mr_ids)
            
            nipr_hr2mr_composed = compute_nipr_HR2MR(imgs_composed, imgs_hr_ids, imgs_mr_ids)
            nipr_hr2mr_common = compute_nipr_HR2MR(imgs_common, imgs_hr_ids, imgs_mr_ids)
            
            nipr_mr2ir_composed = compute_nipr_MR2IR(imgs_composed, imgs_hr_ids, imgs_mr_ids)
            nipr_mr2ir_common = compute_nipr_MR2IR(imgs_common, imgs_hr_ids, imgs_mr_ids)

            # Print metrics for each text
            print(f"\n=== Text {line_idx} [{text_id}] ===")
            print(f"Composed search: Correct={grp_hr_composed:.3f}, Similar={grp_mr_composed:.3f}, Incorrect={grp_ir_composed:.3f}, Total={grp_relevant_composed:.3f}")
            print(f"  NIPR: HR2nonHR={nipr_hr2nonhr_composed:.3f}, HR2MR={nipr_hr2mr_composed:.3f}, MR2IR={nipr_mr2ir_composed:.3f}")
            print(f"Common search: Correct={grp_hr_common:.3f}, Similar={grp_mr_common:.3f}, Incorrect={grp_ir_common:.3f}, Total={grp_relevant_common:.3f}")
            print(f"  NIPR: HR2nonHR={nipr_hr2nonhr_common:.3f}, HR2MR={nipr_hr2mr_common:.3f}, MR2IR={nipr_mr2ir_common:.3f}")
            
            # Display image count statistics
            print(f"Image count - Composed: {len(imgs_composed)}, Common: {len(imgs_common)}")
            print(f"Label count - HR: {len(imgs_hr_ids)}, MR: {len(imgs_mr_ids)}")

            result = {
                "text_id": text_id,
                "grp_hr_composed": grp_hr_composed,
                "grp_mr_composed": grp_mr_composed,
                "grp_ir_composed": grp_ir_composed,
                "grp_relevant_composed": grp_relevant_composed,
                "grp_hr_common": grp_hr_common,
                "grp_mr_common": grp_mr_common,
                "grp_ir_common": grp_ir_common,
                "grp_relevant_common": grp_relevant_common,

                "nipr_hr2nonhr_composed": nipr_hr2nonhr_composed,
                "nipr_hr2nonhr_common": nipr_hr2nonhr_common,
                "nipr_hr2mr_composed": nipr_hr2mr_composed,
                "nipr_hr2mr_common": nipr_hr2mr_common,
                "nipr_mr2ir_composed": nipr_mr2ir_composed,
                "nipr_mr2ir_common": nipr_mr2ir_common
            }
            f_out.write(json.dumps(result) + '\n')
    
    return compute_grp_avg(output_path)


project_root = os.environ.get('PROJECT_ROOT')
assert project_root is not None, "PROJECT_ROOT environment variable must be set"
def evaluate(thresholds, model_name='clip', model_scale='ViT-B/16', dataset_path=f'{project_root}/data/tigr100k', num_res=10):
    lang = 'zh' if model_name == 'cnclip' else 'en'
    feature_dir=f'{dataset_path}/features'
    
    for threshold in thresholds:
        print(f"\nStarting evaluation: {model_name} | {model_scale} | clause retrieval threshold={threshold}")
        print("=" * 60)
        
        results = func(threshold, model_name, model_scale, lang, feature_dir, dataset_path, num_res)
        (grp_hr_composed_avg, grp_mr_composed_avg, grp_ir_composed_avg, grp_relevant_composed_avg, 
            grp_hr_common_avg, grp_mr_common_avg, grp_ir_common_avg, grp_relevant_common_avg,
            nipr_hr2nonhr_composed_avg, nipr_hr2nonhr_common_avg,
            nipr_hr2mr_composed_avg, nipr_hr2mr_common_avg,
            nipr_mr2ir_composed_avg, nipr_mr2ir_common_avg) = results
        
        print("\n" + "=" * 60)
        print(f"CsdCLIP retrieval: GRP_HR={grp_hr_composed_avg:.4f}, GRP_MR={grp_mr_composed_avg:.4f}, GRP_IR={grp_ir_composed_avg:.4f}, GRP_HR+MR={grp_relevant_composed_avg:.4f}")
        print(f"  NIPR_HR2nonHR={nipr_hr2nonhr_composed_avg:.4f}, NIPR_HR2MR={nipr_hr2mr_composed_avg:.4f}, NIPR_MR2IR={nipr_mr2ir_composed_avg:.4f}")
        print(f"{model_name} retrieval: GRP_HR={grp_hr_common_avg:.4f}, GRP_MR={grp_mr_common_avg:.4f}, GRP_IR={grp_ir_common_avg:.4f}, GRP_HR+MR: {grp_relevant_common_avg:.4f}")
        print(f"  NIPR_HR2nonHR={nipr_hr2nonhr_common_avg:.4f}, NIPR_HR2MR={nipr_hr2mr_common_avg:.4f}, NIPR_MR2IR={nipr_mr2ir_common_avg:.4f}")
        print(f"All evaluation completed at {time.strftime('%m-%d %H:%M:%S', time.localtime())}")