import os
import json
import torch
from transformers import BertTokenizer, BertModel
from PIL import Image
import data_utils  # 假设你有这个模块用于加载数据和模型
import cbm  # 假设你有这个模块用于加载cbm模型
from scipy.spatial.distance import cosine

# 初始化BERT模型和tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')

def load_data_and_model():
    # 更改为正确的模型目录
    load_dir = "saved_models/braintumor_cbm_2024_05_22_17_27"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with open(os.path.join(load_dir, "args.txt"), "r") as f:
        args = json.load(f)
    dataset = args["dataset"]
    _, target_preprocess = data_utils.get_target_model(args["backbone"], device)
    model = cbm.load_cbm(load_dir, device)
    val_d_probe = dataset + "_val"
    cls_file = data_utils.LABEL_FILES[dataset]

    val_data_t = data_utils.get_data(val_d_probe, preprocess=target_preprocess)
    val_pil_data = data_utils.get_data(val_d_probe)  # 假设这个函数返回图像文件路径

    with open(cls_file, "r") as f:
        classes = f.read().split("\n")

    with open(os.path.join(load_dir, "concepts.txt"), "r") as f:
        concepts = f.read().split("\n")

    return val_pil_data, val_data_t, classes, concepts, device, model


def get_similarity(a, b):
    # Tokenize and encode the two sentences
    inputs_a = tokenizer(a, return_tensors='pt')
    inputs_b = tokenizer(b, return_tensors='pt')
    
    # Get embeddings
    with torch.no_grad():
        outputs_a = model(**inputs_a)
        outputs_b = model(**inputs_b)
    
    # Get the last hidden states (sentence emb)
    emb_a = outputs_a.last_hidden_state.mean(dim=1).squeeze()
    emb_b = outputs_b.last_hidden_state.mean(dim=1).squeeze()
    
    # Calculate cosine similarity
    similarity = 1 - cosine(emb_a, emb_b)
    return similarity
