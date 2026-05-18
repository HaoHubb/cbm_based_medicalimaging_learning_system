import os
from pathlib import Path
from typing import Any, Callable, Optional
from torchvision.datasets import VisionDataset
from torchvision import datasets, transforms
from PIL import Image
import os
import torch
from torchvision import datasets, transforms, models

import clip
from pytorchcv.model_provider import get_model as ptcv_get_model

DATASET_ROOTS = {
    "imagenet_train": "Imagenet/imagenet-mini/train/",
    "imagenet_val": "Imagenet/imagenet-mini/val/",
    "cub_train": "data/CUB/train/",
    "cub_val": "data/CUB/test/",
    "braintumor_train": "data/braintumor/",
    "braintumor_val": "data/braintumor/",
}

LABEL_FILES = {
    "braintumor": "data/braintumor_classes.txt",
    "places365": "data/categories_places365_clean.txt",
    "imagenet": "data/imagenet_classes.txt",
    "cifar10": "data/cifar10_classes.txt",
    "cifar100": "data/cifar100_classes.txt",
    "cub": "data/cub_classes.txt",
}

class BRTUMOR(VisionDataset):
    def __init__(
        self,
        root: str,
        train: bool = True,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False
    ) -> None:
        # 继承VisionDataset类
        super(BRTUMOR, self).__init__(root, transform=transform, target_transform=target_transform)
        self.train = train
        # 使用.replace('\\', '/')确保路径分隔符正确
        self.data_dir = os.path.join(root, 'Training' if train else 'Testing')
        
        # 加载数据
        self.samples, self.targets = self._load_data()

    def _load_data(self):
        # 加载图像和标签
        samples = []
        targets = []
        # 获取目录中的类别并建立索引
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(sorted(os.listdir(self.data_dir)))}
        for class_name in os.listdir(self.data_dir):
            class_dir = os.path.join(self.data_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    img_path = os.path.join(class_dir, img_name)
                    samples.append((img_path, class_to_idx[class_name]))
                    targets.append(class_to_idx[class_name])
        return samples, targets

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, target = self.samples[index]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            target = self.target_transform(target)
        return image, target

def get_resnet_imagenet_preprocess():
    target_mean = [0.485, 0.456, 0.406]
    target_std = [0.229, 0.224, 0.225]
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=target_mean, std=target_std)
    ])
    return preprocess

def get_data(dataset_name, preprocess=None):
    if dataset_name == "braintumor_train":
        data = BRTUMOR(root=DATASET_ROOTS["braintumor_train"], train=True, transform=preprocess)
    elif dataset_name == "braintumor_val":
        data = BRTUMOR(root=DATASET_ROOTS["braintumor_val"], train=False, transform=preprocess)
    elif dataset_name == "cifar100_train":
        data = datasets.CIFAR100(root=os.path.expanduser("~/.cache"), download=True, train=True, transform=preprocess)
    elif dataset_name == "cifar100_val":
        data = datasets.CIFAR100(root=os.path.expanduser("~/.cache"), download=True, train=False, transform=preprocess)
    elif dataset_name == "cifar10_train":
        data = datasets.CIFAR10(root=os.path.expanduser("~/.cache"), download=True, train=True, transform=preprocess)
    elif dataset_name == "cifar10_val":
        data = datasets.CIFAR10(root=os.path.expanduser("~/.cache"), download=True, train=False, transform=preprocess)
    elif dataset_name == "places365_train":
        try:
            data = datasets.Places365(root=os.path.expanduser("~/.cache"), split='train-standard', small=True, download=True, transform=preprocess)
        except RuntimeError:
            data = datasets.Places365(root=os.path.expanduser("~/.cache"), split='train-standard', small=True, download=False, transform=preprocess)
    elif dataset_name == "places365_val":
        try:
            data = datasets.Places365(root=os.path.expanduser("~/.cache"), split='val', small=True, download=True, transform=preprocess)
        except RuntimeError:
            data = datasets.Places365(root=os.path.expanduser("~/.cache"), split='val', small=True, download=False, transform=preprocess)
    elif dataset_name in DATASET_ROOTS.keys():
        data = datasets.ImageFolder(DATASET_ROOTS[dataset_name], preprocess)
    elif dataset_name == "imagenet_broden":
        data = torch.utils.data.ConcatDataset([
            datasets.ImageFolder(DATASET_ROOTS["imagenet_val"], preprocess), 
            datasets.ImageFolder(DATASET_ROOTS["broden"], preprocess)
        ])
    else:
        raise ValueError(f"Dataset '{dataset_name}' is not supported.")
    return data

def get_targets_only(dataset_name):
    data = get_data(dataset_name)
    if hasattr(data, 'targets'):
        return data.targets
    elif isinstance(data, (datasets.ImageFolder, torch.utils.data.ConcatDataset)):
        return [target for _, target in data]
    else:
        raise ValueError(f"Dataset '{dataset_name}' does not support target extraction.")


def get_target_model(target_name, device):
    if target_name.startswith("clip_"):
        target_name = target_name[5:]
        model, preprocess = clip.load(target_name, device=device)
        target_model = lambda x: model.encode_image(x).float()
    elif target_name == 'resnet18_places':
        target_model = models.resnet18(pretrained=False, num_classes=365).to(device)
        state_dict = torch.load('data/resnet18_places365.pth.tar')['state_dict']
        new_state_dict = {}
        for key in state_dict:
            if key.startswith('module.'):
                new_state_dict[key[7:]] = state_dict[key]
        target_model.load_state_dict(new_state_dict)
        target_model.eval()
        preprocess = get_resnet_imagenet_preprocess()
    elif target_name == 'resnet18_cub':
        target_model = ptcv_get_model("resnet18_cub", pretrained=True).to(device)
        target_model.eval()
        preprocess = get_resnet_imagenet_preprocess()
    elif target_name.endswith("_v2"):
        target_name = target_name[:-3]
        target_name_cap = target_name.replace("resnet", "ResNet")
        weights = eval(f"models.{target_name_cap}_Weights.IMAGENET1K_V2")
        target_model = eval(f"models.{target_name}(weights=weights).to(device)")
        target_model.eval()
        preprocess = weights.transforms()
    else:
        target_name_cap = target_name.replace("resnet", "ResNet")
        weights = eval(f"models.{target_name_cap}_Weights.IMAGENET1K_V1")
        target_model = eval(f"models.{target_name}(weights=weights).to(device)")
        target_model.eval()
        preprocess = weights.transforms()
    return target_model, preprocess
