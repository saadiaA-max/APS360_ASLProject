import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from dataset import SignCrops, LETTERS
from model import make_model

# usage: python src\test_final.py --ckpt checkpoints\best_final.pt --signers p2 --tag final
# Run this on the held-out test signer ONCE, after all choices are made.
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--signers", nargs="+", default=["p2"])
parser.add_argument("--tag", default="test")
args = parser.parse_args()

ck = torch.load(args.ckpt, map_location="cpu")
model = make_model(ck["arch"], len(LETTERS), pretrained=False)
model.load_state_dict(ck["state"])
model.eval()

data = SignCrops(args.signers, False, ck["img_size"], ck["arch"] != "cnn")
loader = DataLoader(data, batch_size=64, shuffle=False, num_workers=0)
preds, labels = [], []
with torch.no_grad():
    for x, y in loader:
        preds.append(model(x).argmax(1))
        labels.append(y)
preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()

print(f"test signers {args.signers}: {len(labels)} images, accuracy = {(preds == labels).mean():.3f}")
cm = confusion_matrix(labels, preds, labels=list(range(len(LETTERS))))
per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
print("per-letter accuracy:", ", ".join(f"{l}:{a:.2f}" for l, a in zip(LETTERS, per_class)))
pairs = [(cm[i, j], LETTERS[i], LETTERS[j]) for i in range(len(LETTERS))
         for j in range(len(LETTERS)) if i != j and cm[i, j] > 0]
print("most confused (true -> predicted):")
for count, t, p in sorted(pairs, reverse=True)[:5]:
    print(f"  {t} -> {p}: {count}")

os.makedirs("results", exist_ok=True)
np.save(os.path.join("results", f"test_confusion_{args.tag}.npy"), cm)
plt.figure(figsize=(8, 7))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(LETTERS)), LETTERS); plt.yticks(range(len(LETTERS)), LETTERS)
plt.xlabel("predicted"); plt.ylabel("true"); plt.colorbar()
plt.title(f"Test on {args.signers}: {args.tag}")
plt.tight_layout()
plt.savefig(os.path.join("results", f"test_confusion_{args.tag}.png"), dpi=150)
