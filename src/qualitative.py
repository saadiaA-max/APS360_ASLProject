import argparse
import os
import matplotlib
matplotlib.use("Agg")  # save the figure without opening a window
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import SignCrops, LETTERS
from model import make_model

# usage: python src\qualitative.py --ckpt checkpoints\best_final.pt --signers p2 --ref saadia --out qualitative_p2.png
# For the most frequent confusions: one misclassified crop, next to a training example of the
# true letter and of the predicted letter.
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt", required=True)
parser.add_argument("--signers", nargs="+", default=["p2"])
parser.add_argument("--ref", default="saadia")  # training signer used for the reference crops
parser.add_argument("--pairs", type=int, default=4)
parser.add_argument("--out", default="qualitative_p2.png")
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
preds, labels = torch.cat(preds).tolist(), torch.cat(labels).tolist()

# group the mistakes by (true letter, predicted letter)
wrong = {}
for i, (p, t) in enumerate(zip(preds, labels)):
    if p != t:
        wrong.setdefault((t, p), []).append(i)
top = sorted(wrong.items(), key=lambda kv: len(kv[1]), reverse=True)[:args.pairs]
if not top:
    raise SystemExit("no mistakes to show")


def reference(letter_idx):
    folder = os.path.join("data", "crops", args.ref, LETTERS[letter_idx])
    return Image.open(os.path.join(folder, sorted(os.listdir(folder))[0])).convert("RGB")


fig, axes = plt.subplots(3, len(top), figsize=(2.2 * len(top), 5.0), squeeze=False)
for col, ((t, p), idxs) in enumerate(top):
    k = idxs[len(idxs) // 2]  # the middle mistake, so the example is not picked by eye
    axes[0, col].imshow(Image.open(data.items[k][0]).convert("RGB"))
    axes[0, col].set_title(f"{args.signers[0]}: true {LETTERS[t]}, read as {LETTERS[p]}\n({len(idxs)} frames)", fontsize=9)
    axes[1, col].imshow(reference(t))
    axes[1, col].set_title(f"{args.ref}: letter {LETTERS[t]}", fontsize=9)
    axes[2, col].imshow(reference(p))
    axes[2, col].set_title(f"{args.ref}: letter {LETTERS[p]}", fontsize=9)
for ax in axes.flat:
    ax.axis("off")
fig.tight_layout()
fig.savefig(args.out, dpi=150)
print("saved", args.out, "for confusions:", [(LETTERS[t], LETTERS[p], len(i)) for (t, p), i in top])
