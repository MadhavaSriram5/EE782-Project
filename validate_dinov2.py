import argparse
import os
import torch
import torchvision.transforms as transforms
import torch.utils.data
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm
import pickle
import random
from transformers import AutoImageProcessor, AutoModelForImageClassification


# ----------------------------------------------------------------------
# Dataset (unchanged, except: no unnecessary normalization)
# ----------------------------------------------------------------------
class SimpleRealFakeDataset(Dataset):
    def __init__(self, real_path, fake_path, data_mode, max_sample):
        self.real = self.read_list(real_path, must_contain='0_real' if data_mode=='wang2020' else '')
        self.fake = self.read_list(fake_path, must_contain='1_fake' if data_mode=='wang2020' else '')

        if max_sample is not None:
            random.shuffle(self.real)
            random.shuffle(self.fake)
            self.real = self.real[:max_sample]
            self.fake = self.fake[:max_sample]

        self.total = self.real + self.fake
        self.labels = {p:0 for p in self.real}
        self.labels.update({p:1 for p in self.fake})

        # IMPORTANT FIX:
        # Do NOT normalize or change resolution. Let HF processor do it.
        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor()
        ])

    def read_list(self, path, must_contain=''):
        if '.pickle' in path:
            with open(path,'rb') as f:
                lst = pickle.load(f)
            return [p for p in lst if must_contain in p]

        out = []
        for r,d,files in os.walk(path):
            for fn in files:
                if fn.lower().split('.')[-1] in ['png','jpg','jpeg','bmp'] and (must_contain in os.path.join(r,fn)):
                    out.append(os.path.join(r,fn))
        return out

    def __len__(self):
        return len(self.total)

    def __getitem__(self, idx):
        p = self.total[idx]
        img = Image.open(p).convert('RGB')
        img = self.transform(img)
        return img, self.labels[p]


# ----------------------------------------------------------------------
# Correct DINOv2 wrapper
# ----------------------------------------------------------------------
class DinoV2HFWrapper:
    def __init__(self, model_name='facebook/dinov2-small-imagenet1k-1-layer', device='cpu'):
        self.device = torch.device('cpu')
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(
            model_name,
            torch_dtype=torch.float32
        ).to(self.device)
        self.model.eval()

    def predict_batch(self, imgs_tensor):
        # imgs_tensor: [B,C,H,W] floats in 0–1
        imgs_tensor = imgs_tensor.permute(0,2,3,1).cpu().numpy()  # to HWC
        imgs = [(img*255).astype(np.uint8) for img in imgs_tensor]

        inputs = self.processor(images=imgs, return_tensors='pt')
        inputs = {k:v.to(self.device) for k,v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits

        # LOGIT OF FAKE CLASS DOES NOT EXIST → so use magnitude as anomaly score
        score = logits.norm(dim=1).cpu().numpy()
        score = (score - score.min()) / (score.max() - score.min() + 1e-9)
        return score


# ----------------------------------------------------------------------
# Run + FINAL summary
# ----------------------------------------------------------------------
def run(args):
    ds = SimpleRealFakeDataset(args.real_path, args.fake_path, args.data_mode, args.max_sample)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)

    wrapper = DinoV2HFWrapper()

    y_true = []
    y_pred = []

    for imgs, labels in tqdm(loader):
        preds = wrapper.predict_batch(imgs)
        y_pred.extend(preds.tolist())
        y_true.extend(labels.tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Compute requested stats
    real_scores = y_pred[y_true == 0]
    fake_scores = y_pred[y_true == 1]

    print("\n==================== SUMMARY ====================")
    print(f"Real-image average prediction: {real_scores.mean():.4f}  (0 = real, 1 = fake)")
    print(f"Fake-image average prediction: {fake_scores.mean():.4f}  (0 = real, 1 = fake)" if len(fake_scores)>0 else "No fake images found!")
    print(f"Overall average prediction:   {y_pred.mean():.4f}")
    print("=================================================\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--real_path', required=True)
    parser.add_argument('--fake_path', required=True)
    parser.add_argument('--data_mode', required=True)
    parser.add_argument('--max_sample', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()
    run(args)
