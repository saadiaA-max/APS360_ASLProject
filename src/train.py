import argparse
import os
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")  # save figures without opening a window
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import confusion_matrix

from dataset import SignCrops, LETTERS
from model import make_model

parser = argparse.ArgumentParser()
parser.add_argument("--train", nargs="+", default=["saadia"])
parser.add_argument("--val", nargs="+", default=["p1"])
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch", type=int, default=64)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--no-aug", action="store_true")
parser.add_argument("--overfit", type=int, default=0)  # sanity check: memorize N images
parser.add_argument("--arch", default="cnn", choices=["cnn", "resnet18"])
parser.add_argument("--freeze", action="store_true")  # resnet18: train only the new output layer
parser.add_argument("--img-size", type=int, default=64)  # resnet18 does better with 96
parser.add_argument("--final", action="store_true")  # train on --train for fixed epochs, no validation
parser.add_argument("--tag", default="run")  # names the output files
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)
imagenet = args.arch != "cnn"

if args.overfit:
    # tiny training set, no augmentation, no dropout; "validation" is the same images
    full = SignCrops(args.train, False, args.img_size, imagenet)
    idx = np.random.RandomState(0).choice(len(full), args.overfit, replace=False)
    train_set = val_set = Subset(full, idx)
    dropout = 0.0
else:
    train_set = SignCrops(args.train, not args.no_aug, args.img_size, imagenet)
    val_set = None if args.final else SignCrops(args.val, False, args.img_size, imagenet)
    dropout = 0.5

train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True, num_workers=0)
val_loader = None if val_set is None else DataLoader(val_set, batch_size=args.batch, shuffle=False, num_workers=0)
print(f"train: {len(train_set)} images, val: {0 if val_set is None else len(val_set)} images, device: {device}")

model = make_model(args.arch, len(LETTERS), dropout, args.freeze).to(device)
trainable = [p for p in model.parameters() if p.requires_grad]
print("parameters:", sum(p.numel() for p in model.parameters()),
      "| trainable:", sum(p.numel() for p in trainable))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(trainable, lr=args.lr)


@torch.no_grad()
def evaluate(loader):
    model.eval()
    total, preds, labels = 0.0, [], []
    for x, y in loader:
        out = model(x.to(device))
        total += criterion(out, y.to(device)).item() * len(y)
        preds.append(out.argmax(1).cpu())
        labels.append(y)
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return total / len(labels), (preds == labels).mean(), preds, labels


def save_checkpoint(path):
    torch.save({"arch": args.arch, "img_size": args.img_size, "state": model.state_dict()}, path)


history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_loss, best_epoch = float("inf"), 0
ckpt = os.path.join("checkpoints", f"best_{args.tag}.pt")

for epoch in range(1, args.epochs + 1):
    model.train()
    if args.freeze:  # keep the frozen backbone's batch-norm statistics fixed too
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
    running, correct, n = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        running += loss.item() * len(y)
        correct += (out.argmax(1) == y).sum().item()
        n += len(y)
    if val_loader is not None:
        val_loss, val_acc, _, _ = evaluate(val_loader)
    else:
        val_loss = val_acc = float("nan")
    history["train_loss"].append(running / n)
    history["train_acc"].append(correct / n)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)
    print(f"epoch {epoch:2d}  train loss {running / n:.3f} acc {correct / n:.3f}  "
          f"val loss {val_loss:.3f} acc {val_acc:.3f}")
    if args.final or val_loss < best_loss:  # final mode keeps the last epoch
        best_loss, best_epoch = val_loss, epoch
        save_checkpoint(ckpt)

if args.overfit:
    print(f"overfit check: final accuracy on the {args.overfit} images = {history['train_acc'][-1]:.3f}")
    raise SystemExit
if args.final:
    print(f"final weights after {args.epochs} epochs saved to {ckpt}")
    raise SystemExit

# learning curves
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
epochs = list(range(1, len(history["train_loss"]) + 1))
axes[0].plot(epochs, history["train_loss"], label="train")
axes[0].plot(epochs, history["val_loss"], label="validation")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
axes[1].plot(epochs, history["train_acc"], label="train")
axes[1].plot(epochs, history["val_acc"], label="validation")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].legend()
for ax in axes:
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
fig.suptitle(f"{args.tag}: train {args.train}, validate {args.val}")
fig.tight_layout()
fig.savefig(os.path.join("results", f"learning_curve_{args.tag}.png"), dpi=150)
plt.close(fig)

# final report from the best checkpoint (lowest validation loss)
model.load_state_dict(torch.load(ckpt, map_location=device)["state"])
val_loss, val_acc, preds, labels = evaluate(val_loader)
print(f"\nbest epoch {best_epoch}: validation accuracy = {val_acc:.3f} on {args.val}")

cm = confusion_matrix(labels, preds, labels=list(range(len(LETTERS))))
np.save(os.path.join("results", f"cnn_confusion_{args.tag}.npy"), cm)  # used by the word decoder
per_class = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
print("per-letter accuracy:", ", ".join(f"{l}:{a:.2f}" for l, a in zip(LETTERS, per_class)))
pairs = [(cm[i, j], LETTERS[i], LETTERS[j]) for i in range(len(LETTERS))
         for j in range(len(LETTERS)) if i != j and cm[i, j] > 0]
print("most confused (true -> predicted):")
for count, t, p in sorted(pairs, reverse=True)[:5]:
    print(f"  {t} -> {p}: {count}")

plt.figure(figsize=(8, 7))
plt.imshow(cm, cmap="Blues")
plt.xticks(range(len(LETTERS)), LETTERS); plt.yticks(range(len(LETTERS)), LETTERS)
plt.xlabel("predicted"); plt.ylabel("true"); plt.colorbar()
plt.title(f"CNN {args.tag}: validation")
plt.tight_layout()
plt.savefig(os.path.join("results", f"cnn_confusion_{args.tag}.png"), dpi=150)
plt.close()

# save a few misclassified crops for the qualitative results
bad = np.where(preds != labels)[0][:4]
out_dir = os.path.join("results", f"misclassified_{args.tag}")
os.makedirs(out_dir, exist_ok=True)
for k in bad:
    src = val_set.items[k][0]
    name = f"{k}_true{LETTERS[labels[k]]}_pred{LETTERS[preds[k]]}.jpg"
    shutil.copy(src, os.path.join(out_dir, name))
print(f"saved {len(bad)} misclassified crops to {out_dir}")
