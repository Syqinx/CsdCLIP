export PROJECT_ROOT="$(pwd)"

# CsdCLIP with CLIP-RN50, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name clip --model_scale RN50 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10

# CsdCLIP with CLIP-ViT-B/16, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name clip --model_scale ViT-B/16 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10

# CsdCLIP with CLIP-ViT-L/14, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name clip --model_scale ViT-L/14 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10

# CsdCLIP with CN-CLIP-ViT-B/16, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name cnclip --model_scale ViT-B/16 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10

# CsdCLIP with CN-CLIP-ViT-L/14, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name cnclip --model_scale ViT-L/14 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10

# CsdCLIP with Long-CLIP-ViT-B/16, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name longclip --model_scale ViT-B/16 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10

# CsdCLIP with FG-CLIP-ViT-B/16, Top-10 retrieval
python $PROJECT_ROOT/model/model.py --model_name fgclip --model_scale ViT-B/16 --dataset_path ${DATAPATH}/tigr100k --gpu 0 --num_res 10