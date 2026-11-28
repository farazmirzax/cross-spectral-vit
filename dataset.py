import os
import random
import xml.etree.ElementTree as ET
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class CrossSpectralDataset(Dataset):
    """
    Loads paired RGB and Thermal images with real LLVIP XML label parsing
    and optional RGB degradation (darkness/noise) to test cross-spectral robustness.
    """
    def __init__(self, rgb_dir, thermal_dir, xml_dir=None, img_size=224, is_train=True, rgb_corrupt=False):
        self.rgb_dir = rgb_dir
        self.thermal_dir = thermal_dir
        self.xml_dir = xml_dir
        self.img_size = img_size
        self.is_train = is_train
        self.rgb_corrupt = rgb_corrupt

        rgb_files = set(os.listdir(rgb_dir))
        thermal_files = set(os.listdir(thermal_dir))
        self.filenames = sorted(list(rgb_files.intersection(thermal_files)))

    def __len__(self):
        return len(self.filenames)

    def _get_label_from_xml(self, fname):
        """
        Parses Pascal VOC XML annotation.
        Task: Binary classification -> High-Density Scene (>= 3 targets: 1.0) vs Sparse Scene (< 3 targets: 0.0).
        """
        if self.xml_dir is None:
            return torch.tensor(1.0, dtype=torch.float32)

        xml_name = os.path.splitext(fname)[0] + ".xml"
        xml_path = os.path.join(self.xml_dir, xml_name)
        
        if not os.path.exists(xml_path):
            return torch.tensor(0.0, dtype=torch.float32)

        tree = ET.parse(xml_path)
        objects = tree.getroot().findall("object")
        label = 1.0 if len(objects) >= 3 else 0.0
        return torch.tensor(label, dtype=torch.float32)

    def _synchronized_transform(self, rgb_img, thermal_img):
        rgb_img = TF.resize(rgb_img, [self.img_size, self.img_size])
        thermal_img = TF.resize(thermal_img, [self.img_size, self.img_size])

        if self.is_train and random.random() > 0.5:
            rgb_img = TF.hflip(rgb_img)
            thermal_img = TF.hflip(thermal_img)

        # Simulate extreme low-light / smoke occlusion on RGB during robustness testing
        if self.rgb_corrupt:
            rgb_img = TF.adjust_brightness(rgb_img, brightness_factor=0.15)
            rgb_img = TF.gaussian_blur(rgb_img, kernel_size=[9, 9])

        rgb_tensor = TF.to_tensor(rgb_img)
        thermal_tensor = TF.to_tensor(thermal_img)

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        rgb_tensor = TF.normalize(rgb_tensor, mean=mean, std=std)
        thermal_tensor = TF.normalize(thermal_tensor, mean=mean, std=std)

        return rgb_tensor, thermal_tensor

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        rgb_img = Image.open(os.path.join(self.rgb_dir, fname)).convert("RGB")
        thermal_img = Image.open(os.path.join(self.thermal_dir, fname)).convert("RGB")

        rgb_tensor, thermal_tensor = self._synchronized_transform(rgb_img, thermal_img)
        label = self._get_label_from_xml(fname)

        return {
            "rgb": rgb_tensor,
            "thermal": thermal_tensor,
            "label": label,
            "filename": fname
        }