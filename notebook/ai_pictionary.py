# %% [markdown]
# # AI Pictionary: recognising drawings while they are being drawn
# **AI335 Deep Learning, Track B (Sequence Learning)**
#
# We read a drawing as a *sequence of points* and guess what it is.
#
# | Part | What happens |
# |---|---|
# | Experiment 1 | Dataset, preprocessing, baseline model |
# | Experiment 2 | SGD vs SGD with momentum vs Adam |
# | Experiment 3 | CPU vs GPU speed |
# | Experiment 4 | LSTM vs BiLSTM vs Transformer |
# | Experiment 5 | Generalisation and error analysis |
# | Improvement | Training on half-finished drawings |

# %% [markdown]
# ## Settings

# %%
# KEY POINT (settings): all the numbers you may want to change are in this cell.
QUICK = False   # True = tiny run only to check that the code works

CATEGORIES = [
    "airplane", "alarm clock", "ambulance", "angel", "ant", "apple", "axe", "banana", "basketball", "bed",
    "bee", "bicycle", "bird", "birthday cake", "book", "bowtie", "bridge", "broom", "bus", "butterfly",
    "cactus", "camel", "camera", "campfire", "candle", "car", "carrot", "castle", "cat", "chair",
    "clock", "cloud", "coffee cup", "computer", "cookie", "cow", "crab", "crown", "cup", "diamond",
    "dog", "dolphin", "donut", "door", "dragon", "drums", "duck", "ear", "elephant", "envelope",
    "eye", "eyeglasses", "face", "fish", "flamingo", "flower", "fork", "frog", "giraffe", "guitar",
    "hamburger", "hammer", "hand", "hat", "headphones", "hedgehog", "helicopter", "horse", "hot air balloon", "house",
    "ice cream", "key", "ladder", "leaf", "light bulb", "lightning", "lion", "lollipop", "moon", "mountain",
    "mushroom", "octopus", "owl", "palm tree", "pants", "penguin", "pig", "pineapple", "pizza", "rabbit",
    "rainbow", "sailboat", "scissors", "shark", "shoe", "smiley face", "snail", "snake", "snowman", "star",
]
PER_CLASS = 5000                 # KEY POINT (dataset size): drawings per category (100 x 5,000 = 500,000)
SEED = 42                        # fixed seed: the split and the results can be repeated
BATCH_SIZE = 512                 # KEY POINT (batch size): drawings used for one weight update
OPTIMIZER_EPOCHS = 10            # Experiment 2
EPOCHS = 20                      # KEY POINT (epochs): Experiments 1, 4 and the improvement
LR_CHOICES = {                   # KEY POINT (learning rates): the values tried for each optimizer
    "SGD": [0.1, 0.3, 1.0],
    "SGD + momentum": [0.03, 0.1, 0.3],
    "Adam": [0.0003, 0.001, 0.003],
}
BENCH_STEPS = 20                 # Experiment 3

if QUICK:
    CATEGORIES = CATEGORIES[:10]
    PER_CLASS, BATCH_SIZE, OPTIMIZER_EPOCHS, EPOCHS, BENCH_STEPS = 200, 64, 2, 2, 3
    LR_CHOICES = {name: values[1:2] for name, values in LR_CHOICES.items()}

assert len(CATEGORIES) == len(set(CATEGORIES))

# %%
import json, math, os, platform, random, subprocess, threading, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn

OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs"
os.makedirs(OUT, exist_ok=True)
# KEY POINT (CPU or GPU): the notebook uses the GPU when there is one, otherwise the CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def run_command(command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


ENVIRONMENT = {
    "CPU": cpu_name(),
    "CPU cores": os.cpu_count(),
    "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    "Python": platform.python_version(),
    "PyTorch": torch.__version__,
    "CUDA": torch.version.cuda or "none",
    "NumPy": np.__version__,
    "scikit-learn": sklearn.__version__,
}
for key, value in ENVIRONMENT.items():
    print(f"{key:14s}: {value}")
print()
print(run_command(["nvidia-smi"]) or "nvidia-smi is not available (running on CPU)")

results = {"environment": ENVIRONMENT, "config": {
    "categories": len(CATEGORIES), "per_class": PER_CLASS, "batch_size": BATCH_SIZE,
    "epochs": EPOCHS, "optimizer_epochs": OPTIMIZER_EPOCHS, "seed": SEED, "quick": QUICK}}


def save_results():
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=1)


def show_table(rows, filename):
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/{filename}", index=False)
    print(table.to_string(index=False))
    return table


def save_figure(name):
    plt.tight_layout()
    plt.savefig(f"{OUT}/{name}", dpi=140, bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## Drawing → numbers
# The code below is the file `strokes.py`. The demo app uses exactly the same functions.

# %% [include src/strokes.py]

# %% [markdown]
# ## The models
# The code below is the file `model.py`.

# %% [include src/model.py]

# %% [markdown]
# # Experiment 1: Dataset and baseline
# **Quick, Draw!** (Google, CC BY 4.0): drawings made by players of an online game.
# We use the *simplified* files and keep only drawings that the game recognised
# (`recognized = true`), which removes many empty or unfinished ones.

# %%
# KEY POINT (where the dataset comes from): Google's public Quick, Draw! files, one file per category
BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"


def download_category(name):
    """Read the file line by line and stop as soon as we have enough drawings."""
    for attempt in range(4):
        try:
            points, lengths, full_lengths, stroke_counts = [], [], [], []
            with urllib.request.urlopen(BASE_URL + urllib.parse.quote(name) + ".ndjson", timeout=60) as response:
                for line in response:
                    record = json.loads(line)
                    if not record["recognized"]:     # KEY POINT (cleaning): skip drawings the game did not recognise
                        continue
                    packed, n = pack(record["drawing"])
                    if n < 2:
                        continue
                    points.append(packed)
                    lengths.append(n)
                    full_lengths.append(sum(len(s[0]) for s in record["drawing"]))
                    stroke_counts.append(len(record["drawing"]))
                    if len(points) == PER_CLASS:
                        break
            if len(points) < PER_CLASS:
                raise ValueError(f"only {len(points)} drawings")
            return np.stack(points), np.array(lengths), np.array(full_lengths), np.array(stroke_counts)
        except Exception as error:
            print(f"retrying {name}: {error}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"could not download {name}")


start = time.time()
with ThreadPoolExecutor(max_workers=8) as pool:
    downloaded = list(pool.map(download_category, CATEGORIES))

all_points = np.concatenate([d[0] for d in downloaded])
all_lengths = np.concatenate([d[1] for d in downloaded])
full_lengths = np.concatenate([d[2] for d in downloaded])
stroke_counts = np.concatenate([d[3] for d in downloaded])
all_labels = np.repeat(np.arange(len(CATEGORIES)), PER_CLASS)
del downloaded
print(f"{len(all_labels):,} drawings, {len(CATEGORIES)} categories, downloaded in {time.time() - start:.0f} s")
print("array shape:", all_points.shape, "(drawings, points, x/y/pen_up)")

# %% [markdown]
# ## Explore the data

# %%
def strokes_of(packed, length):
    """Split a packed array back into separate strokes (for plotting)."""
    points = packed[:length].astype(float)
    ends = np.where(points[:, 2] > 0.5)[0] + 1
    return [piece for piece in np.split(points[:, :2], ends) if len(piece)]


def plot_drawing(axis, packed, length, title=""):
    for stroke in strokes_of(packed, length):
        axis.plot(stroke[:, 0], stroke[:, 1], color="black", linewidth=1.6, marker="" if len(stroke) > 1 else ".")
    axis.set_xlim(-8, 263)
    axis.set_ylim(263, -8)          # y grows downwards, like on a screen
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, fontsize=9)


rng = np.random.default_rng(SEED)
shown = rng.choice(len(CATEGORIES), size=min(10, len(CATEGORIES)), replace=False)
figure, axes = plt.subplots(len(shown), 8, figsize=(11, 1.35 * len(shown)))
for row, label in enumerate(shown):
    for column, index in enumerate(rng.choice(np.where(all_labels == label)[0], 8, replace=False)):
        plot_drawing(axes[row, column], all_points[index], all_lengths[index], CATEGORIES[label] if column == 0 else "")
figure.suptitle("Sample drawings (one category per row)")
save_figure("data_samples.png")

figure, axes = plt.subplots(1, 3, figsize=(13, 3.4))
axes[0].hist(np.clip(full_lengths, 0, 200), bins=50)
axes[0].axvline(MAX_POINTS, color="red", linestyle="--", label=f"limit = {MAX_POINTS}")
axes[0].set(title="Points per drawing", xlabel="points", ylabel="drawings")
axes[0].legend()
axes[1].hist(np.clip(stroke_counts, 0, 25), bins=range(1, 27))
axes[1].set(title="Strokes per drawing", xlabel="strokes")
axes[2].bar(range(len(CATEGORIES)), np.bincount(all_labels))
axes[2].set(title="Drawings per category (balanced)", xlabel="category number")
save_figure("data_distributions.png")

data_stats = {
    "total_drawings": int(len(all_labels)),
    "median_points": float(np.median(full_lengths)),
    "mean_points": float(full_lengths.mean()),
    "percent_longer_than_limit": float((full_lengths > MAX_POINTS).mean() * 100),
    "median_strokes": float(np.median(stroke_counts)),
}
results["data"] = data_stats
print(data_stats)
results["categories"] = CATEGORIES

# %% [markdown]
# ## Preprocessing example and data split
# Each point becomes 5 numbers: `x, y, dx, dy, pen_up`.
# Split per category: **70% training, 15% validation, 15% test**. All models use this same split.

# %%
example = int(rng.integers(len(all_labels)))
features = make_features(torch.tensor(all_points[example:example + 1], dtype=torch.float32),
                         torch.tensor(all_lengths[example:example + 1]))
print("category:", CATEGORIES[all_labels[example]], "| points:", all_lengths[example])
print(pd.DataFrame(features[0, :8].numpy(), columns=["x", "y", "dx", "dy", "pen_up"]).round(3).to_string())

# %%
# KEY POINT (train / validation / test split): 70% / 15% / 15% inside every category, same split for all models
split_rng = np.random.default_rng(SEED)
train_ids, val_ids, test_ids = [], [], []
for label in range(len(CATEGORIES)):
    ids = split_rng.permutation(np.where(all_labels == label)[0])
    a, b = int(0.70 * len(ids)), int(0.85 * len(ids))
    train_ids.extend(ids[:a])
    val_ids.extend(ids[a:b])
    test_ids.extend(ids[b:])
split_rng.shuffle(train_ids)      # mix the categories
assert not (set(train_ids) & set(val_ids)) and not (set(train_ids) & set(test_ids)) and not (set(val_ids) & set(test_ids))


def make_split(ids):
    ids = np.array(ids)
    return (torch.from_numpy(all_points[ids]).to(device),
            torch.from_numpy(all_lengths[ids]).long().to(device),
            torch.from_numpy(all_labels[ids]).long().to(device))


train_data, val_data, test_data = make_split(train_ids), make_split(val_ids), make_split(test_ids)
results["split"] = {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)}
print(results["split"])

# %% [markdown]
# ## Training and evaluation functions

# %%
# KEY POINT (loss function): cross-entropy. It also applies the softmax, so the models output raw scores.
loss_function = nn.CrossEntropyLoss()


@torch.no_grad()
def predict(model, data, fraction=1.0):
    """Scores for every drawing. fraction < 1 shows the model only the start of it."""
    model.eval()
    points, lengths, _ = data
    scores = []
    for i in range(0, len(points), 1024):
        batch_points, batch_lengths = points[i:i + 1024].float(), lengths[i:i + 1024]
        if fraction < 1.0:
            batch_points, batch_lengths = cut_drawings(batch_points, batch_lengths, fraction)
        scores.append(model(batch_points, batch_lengths))
    return torch.cat(scores)


def evaluate(model, data, fraction=1.0):
    """KEY POINT (evaluation): loss, accuracy and top-3 accuracy of a model on a data part."""
    scores = predict(model, data, fraction)
    labels = data[2]
    top3 = scores.topk(3, dim=1).indices
    return {
        "loss": loss_function(scores, labels).item(),
        "accuracy": (scores.argmax(1) == labels).float().mean().item() * 100,
        "top3": (top3 == labels[:, None]).any(1).float().mean().item() * 100,
    }


def train_model(model, optimizer, epochs, cosine=False, augment=False, label=""):
    """KEY POINT (the training loop): train and record loss/accuracy after every epoch.
    Keeps the best validation weights.
    """
    points, lengths, labels = train_data
    steps_per_epoch = len(points) // BATCH_SIZE
    # KEY POINT (learning-rate schedule): cosine = the learning rate falls smoothly to zero
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * steps_per_epoch) if cosine else None
    history, best_accuracy, best_weights = [], -1.0, None
    order_rng = torch.Generator().manual_seed(SEED)

    for epoch in range(1, epochs + 1):
        model.train()
        start = time.time()
        order = torch.randperm(len(points), generator=order_rng).to(points.device)
        total_loss, total_correct = 0.0, 0
        for step in range(steps_per_epoch):
            ids = order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE]
            batch_points, batch_lengths, batch_labels = points[ids].float(), lengths[ids], labels[ids]
            if augment:   # KEY POINT (our improvement): half of the drawings are cut off at a random place
                fraction = torch.rand(len(ids), device=ids.device) * 0.85 + 0.15
                keep_whole = torch.rand(len(ids), device=ids.device) < 0.5
                fraction = torch.where(keep_whole, torch.ones_like(fraction), fraction)
                batch_points, batch_lengths = cut_drawings(batch_points, batch_lengths, fraction)

            # KEY POINT (one training step): forward -> loss -> backward -> optimizer step
            scores = model(batch_points, batch_lengths)         # 1. forward pass: the model guesses
            loss = loss_function(scores, batch_labels)          # 2. loss: how wrong the guesses are
            optimizer.zero_grad()                               # clear the old gradients
            loss.backward()                                     # 3. backward pass: gradients of every weight
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # keeps training stable
            optimizer.step()                                    # 4. the optimizer changes the weights
            if scheduler:
                scheduler.step()
            total_loss += loss.detach()
            total_correct += (scores.argmax(1) == batch_labels).sum()
        train_seconds = time.time() - start

        validation = evaluate(model, val_data)
        row = {"epoch": epoch,
               "train_loss": float(total_loss) / steps_per_epoch,
               "train_accuracy": float(total_correct) / (steps_per_epoch * BATCH_SIZE) * 100,
               "val_loss": validation["loss"], "val_accuracy": validation["accuracy"],
               "seconds": train_seconds}
        history.append(row)
        print(f"{label} epoch {epoch:2d}/{epochs} | train loss {row['train_loss']:.3f} acc {row['train_accuracy']:5.1f}% "
              f"| val loss {row['val_loss']:.3f} acc {row['val_accuracy']:5.1f}% | {train_seconds:.0f} s", flush=True)
        if validation["accuracy"] > best_accuracy:     # KEY POINT (best model): remember the best validation epoch
            best_accuracy = validation["accuracy"]
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_weights)
    return history


def new_model(name):
    """KEY POINT (creating a model): same seed = same starting weights, so comparisons are fair."""
    seed_everything()
    return build_model(name, len(CATEGORIES)).to(device)

# %% [markdown]
# ## GPU usage monitor
# While a model trains we ask `nvidia-smi` every 2 seconds how busy the GPU is.
# This is our proof that training really ran on the GPU.

# %%
class GpuMonitor:
    def __init__(self):
        self.rows, self.snapshot, self.running = [], "", False

    def _watch(self):
        start = time.time()
        while self.running:
            line = run_command(["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu,memory.used",
                                "--format=csv,noheader,nounits"])
            if line:
                busy, memory = (float(v) for v in line.split(","))
                self.rows.append({"seconds": round(time.time() - start, 1), "gpu_percent": busy, "memory_mb": memory})
                if busy > 30 and time.time() - start > 20 and not self.snapshot:
                    self.snapshot = run_command(["nvidia-smi"])
            time.sleep(2)

    def __enter__(self):
        if torch.cuda.is_available():
            self.running = True
            self.thread = threading.Thread(target=self._watch, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.running:
            self.running = False
            self.thread.join()

# %% [markdown]
# ## Baseline model: a small LSTM
# One LSTM layer reads the points in order. It keeps a "memory" that is updated at every point;
# the memory after the last point is used to guess the category.

# %%
histories, models = {}, {}
models["LSTM"] = new_model("LSTM")
print(models["LSTM"])
total, trainable = count_parameters(models["LSTM"])
print(f"parameters: {total:,} (trainable: {trainable:,})\n")

# KEY POINT (training the baseline): Adam optimizer, learning rate 0.002, cosine schedule
histories["LSTM"] = train_model(models["LSTM"], torch.optim.Adam(models["LSTM"].parameters(), lr=0.002),
                                EPOCHS, cosine=True, label="LSTM")
baseline = evaluate(models["LSTM"], test_data)
results["baseline"] = baseline
print(f"\nBaseline TEST accuracy: {baseline['accuracy']:.2f}% (top-3: {baseline['top3']:.2f}%)")
print(f"Guessing at random would give {100 / len(CATEGORIES):.2f}%")
torch.save(models["LSTM"].state_dict(), f"{OUT}/lstm.pt")
save_results()

# %% [markdown]
# # Experiment 2: SGD vs SGD with momentum vs Adam
# Same model (**BiLSTM**), same data split, same batch size, same starting weights.
# Only the optimizer and its learning rate differ.
#
# **Step 1:** a short search (1 epoch) to pick a good learning rate for each optimizer.

# %%
# KEY POINT (the three optimizers): this is where SGD, SGD + momentum and Adam are created
def make_optimizer(name, parameters, lr):
    if name == "SGD":
        return torch.optim.SGD(parameters, lr=lr)
    if name == "SGD + momentum":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9)    # momentum = 0.9
    return torch.optim.Adam(parameters, lr=lr)


search_rows, best_lr = [], {}
for name, choices in LR_CHOICES.items():
    scores = {}
    for lr in choices:
        model = new_model("BiLSTM")
        history = train_model(model, make_optimizer(name, model.parameters(), lr), 1, label=f"[search] {name} lr={lr}")
        scores[lr] = history[-1]["val_loss"]
        search_rows.append({"optimizer": name, "learning_rate": lr, "val_loss": round(history[-1]["val_loss"], 4),
                            "val_accuracy": round(history[-1]["val_accuracy"], 2)})
    best_lr[name] = min(scores, key=scores.get)
print()
show_table(search_rows, "lr_search.csv")
print("\nchosen learning rates:", best_lr)

# %% [markdown]
# **Step 2:** train with each optimizer using its chosen learning rate.

# %%
optimizer_histories = {}
for name in LR_CHOICES:
    model = new_model("BiLSTM")
    optimizer_histories[name] = train_model(model, make_optimizer(name, model.parameters(), best_lr[name]),
                                            OPTIMIZER_EPOCHS, label=name)
    print()

# %%
figure, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for name, history in optimizer_histories.items():
    epochs = [row["epoch"] for row in history]
    axes[0].plot(epochs, [row["train_loss"] for row in history], marker="o", markersize=3, label=name)
    axes[1].plot(epochs, [row["val_loss"] for row in history], marker="o", markersize=3, label=name)
    axes[2].plot(epochs, [row["val_accuracy"] for row in history], marker="o", markersize=3, label=name)
for axis, title in zip(axes, ["Training loss", "Validation loss", "Validation accuracy (%)"]):
    axis.set(title=title, xlabel="epoch")
    axis.grid(alpha=0.3)
    axis.legend()
save_figure("optimizers.png")

optimizer_rows = []
for name, history in optimizer_histories.items():
    reached = next((row["epoch"] for row in history if row["val_accuracy"] >= 50), None)
    optimizer_rows.append({
        "optimizer": name, "learning_rate": best_lr[name], "batch_size": BATCH_SIZE, "epochs": OPTIMIZER_EPOCHS,
        "final_train_loss": round(history[-1]["train_loss"], 3), "final_val_loss": round(history[-1]["val_loss"], 3),
        "final_val_accuracy": round(history[-1]["val_accuracy"], 2),
        "epochs_to_50_percent": reached if reached else "not reached"})
show_table(optimizer_rows, "optimizers.csv")
results["optimizers"] = {"search": search_rows, "table": optimizer_rows, "histories": optimizer_histories}
save_results()

# %% [markdown]
# # Experiment 3: CPU vs GPU
# The same model, input size, batch size and number of training steps on both devices.
# The first 3 steps are a warm-up and are not timed.

# %%
BENCH_BATCH = 256
bench_points = torch.from_numpy(all_points[train_ids[:BENCH_BATCH]]).float()
bench_lengths = torch.from_numpy(all_lengths[train_ids[:BENCH_BATCH]]).long()
bench_labels = torch.from_numpy(all_labels[train_ids[:BENCH_BATCH]]).long()


# KEY POINT (CPU vs GPU timing): the same training steps are timed on the CPU and on the GPU
def time_training(name, where):
    model = new_model(name).to(where)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    points, lengths, labels = bench_points.to(where), bench_lengths.to(where), bench_labels.to(where)

    def one_step():
        optimizer.zero_grad()
        loss_function(model(points, lengths), labels).backward()
        optimizer.step()

    for _ in range(3):
        one_step()
    if where == "cuda":
        torch.cuda.synchronize()      # wait until the GPU has really finished
    start = time.time()
    for _ in range(BENCH_STEPS):
        one_step()
    if where == "cuda":
        torch.cuda.synchronize()
    return time.time() - start


speed_rows = []
for name in ["BiLSTM", "Transformer"]:
    cpu_seconds = time_training(name, "cpu")
    row = {"model": name, "batch_size": BENCH_BATCH, "steps": BENCH_STEPS, "input": f"{MAX_POINTS} points x 5",
           "cpu_seconds": round(cpu_seconds, 2)}
    if torch.cuda.is_available():
        gpu_seconds = time_training(name, "cuda")
        row["gpu_seconds"] = round(gpu_seconds, 2)
        row["speedup"] = round(cpu_seconds / gpu_seconds, 1)
    speed_rows.append(row)

print("CPU:", ENVIRONMENT["CPU"], f"({torch.get_num_threads()} threads)")
print("GPU:", ENVIRONMENT["GPU"])
print("PyTorch", ENVIRONMENT["PyTorch"], "| CUDA", ENVIRONMENT["CUDA"], "\n")
show_table(speed_rows, "cpu_gpu.csv")
results["speed"] = {"rows": speed_rows, "cpu_threads": torch.get_num_threads()}
save_results()

# %%
if torch.cuda.is_available():
    figure, axis = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(speed_rows))
    axis.bar(x - 0.2, [r["cpu_seconds"] for r in speed_rows], 0.4, label="CPU")
    axis.bar(x + 0.2, [r["gpu_seconds"] for r in speed_rows], 0.4, label="GPU")
    for i, r in enumerate(speed_rows):
        axis.text(i, r["cpu_seconds"], f"{r['speedup']}x faster on GPU", ha="center", va="bottom")
    axis.set_xticks(x, [r["model"] for r in speed_rows])
    axis.set(ylabel="seconds", title=f"Time for {BENCH_STEPS} training steps")
    axis.margins(y=0.15)
    axis.legend()
    save_figure("cpu_gpu.png")

# %% [markdown]
# # Experiment 4: Comparing the architectures
# * **LSTM (baseline):** reads forwards only, one layer.
# * **BiLSTM:** two layers that read forwards and backwards.
# * **Transformer (modern):** no memory passed step by step; *self-attention* lets every point
#   compare itself with all other points at once.
#
# Same split, batch size, optimizer (Adam), cosine learning-rate schedule and number of epochs.

# %%
# KEY POINT (comparing the models): each is trained with Adam + cosine schedule; this is its learning rate
LEARNING_RATES = {"BiLSTM": 0.002, "Transformer": 0.001}
gpu_log = {}
for name, lr in LEARNING_RATES.items():
    models[name] = new_model(name)
    print(models[name], "\n")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with GpuMonitor() as monitor:
        histories[name] = train_model(models[name], torch.optim.Adam(models[name].parameters(), lr=lr),
                                      EPOCHS, cosine=True, label=name)
    gpu_log[name] = {"rows": monitor.rows, "snapshot": monitor.snapshot,
                     "peak_memory_mb": torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0}
    torch.save(models[name].state_dict(), f"{OUT}/{name.lower()}.pt")
    print()

# %% [markdown]
# ## Proof of GPU use

# %%
if torch.cuda.is_available() and any(gpu_log[n]["rows"] for n in gpu_log):
    figure, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    for name, log in gpu_log.items():
        seconds = [r["seconds"] for r in log["rows"]]
        axes[0].plot(seconds, [r["gpu_percent"] for r in log["rows"]], marker=".", markersize=3, label=name)
        axes[1].plot(seconds, [r["memory_mb"] for r in log["rows"]], marker=".", markersize=3, label=name)
    axes[0].set(title="GPU utilisation during training (%)", xlabel="seconds", ylim=(0, 105))
    axes[1].set(title="GPU memory used (MB)", xlabel="seconds")
    axes[0].legend()
    axes[1].legend()
    save_figure("gpu_usage.png")
    snapshot = gpu_log["Transformer"]["snapshot"] or gpu_log["BiLSTM"]["snapshot"]
    print(snapshot)
    with open(f"{OUT}/nvidia_smi_during_training.txt", "w") as f:
        f.write(snapshot)
    results["gpu_usage"] = {name: {
        "mean_percent": float(np.mean([r["gpu_percent"] for r in log["rows"]])) if log["rows"] else 0,
        "max_percent": float(max([r["gpu_percent"] for r in log["rows"]], default=0)),
        "peak_memory_mb": log["peak_memory_mb"]} for name, log in gpu_log.items()}
    print(results["gpu_usage"])

# %% [markdown]
# ## Results on the test set

# %%
def cpu_milliseconds(model):
    """Time to guess ONE drawing on a CPU (what the demo on a laptop does)."""
    copy = build_model(next(k for k, v in MODELS.items() if isinstance(model, v)), len(CATEGORIES))
    copy.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})
    copy.eval()
    points, lengths = bench_points[:1], bench_lengths[:1]
    with torch.no_grad():
        copy(points, lengths)
        start = time.time()
        for _ in range(50):
            copy(points, lengths)
    return (time.time() - start) / 50 * 1000


test_labels = test_data[2].cpu().numpy()
comparison_rows = []
for name in ["LSTM", "BiLSTM", "Transformer"]:
    model = models[name]
    predicted = predict(model, test_data).argmax(1).cpu().numpy()
    test = evaluate(model, test_data)
    total, trainable = count_parameters(model)
    history = histories[name]
    best = max(history, key=lambda r: r["val_accuracy"])
    comparison_rows.append({
        "model": name, "total_parameters": total, "trainable_parameters": trainable,
        "val_accuracy": round(best["val_accuracy"], 2), "test_accuracy": round(test["accuracy"], 2),
        "test_top3": round(test["top3"], 2), "macro_f1": round(f1_score(test_labels, predicted, average="macro") * 100, 2),
        "seconds_per_epoch": round(float(np.mean([r["seconds"] for r in history])), 1),
        "cpu_ms_per_drawing": round(cpu_milliseconds(model), 1)})
show_table(comparison_rows, "comparison.csv")
results["comparison"] = comparison_rows
results["histories"] = histories
save_results()

# %% [markdown]
# # Experiment 5: Generalisation and errors
# If training accuracy keeps rising while validation accuracy stops (or validation loss rises),
# the model is **overfitting**. If both stay low, it is **underfitting**.

# %%
# KEY POINT (overfitting check): training curves (blue) against validation curves (orange)
figure, axes = plt.subplots(2, 3, figsize=(14, 6.4))
for column, name in enumerate(["LSTM", "BiLSTM", "Transformer"]):
    history = histories[name]
    epochs = [row["epoch"] for row in history]
    for row_number, kind in enumerate(["loss", "accuracy"]):
        axis = axes[row_number, column]
        axis.plot(epochs, [row[f"train_{kind}"] for row in history], label="training")
        axis.plot(epochs, [row[f"val_{kind}"] for row in history], label="validation")
        axis.set(title=f"{name}: {kind}", xlabel="epoch")
        axis.grid(alpha=0.3)
        axis.legend()
save_figure("learning_curves.png")

gap_rows = []
for name in ["LSTM", "BiLSTM", "Transformer"]:
    train_part = tuple(t[:len(test_data[0])] for t in train_data)
    train_result, val_result, test_result = (evaluate(models[name], d) for d in (train_part, val_data, test_data))
    gap_rows.append({"model": name, "train_accuracy": round(train_result["accuracy"], 2),
                     "val_accuracy": round(val_result["accuracy"], 2), "test_accuracy": round(test_result["accuracy"], 2),
                     "train_minus_test": round(train_result["accuracy"] - test_result["accuracy"], 2)})
show_table(gap_rows, "generalisation.csv")
results["generalisation"] = gap_rows

# %% [markdown]
# `train_accuracy` above is measured on training drawings in "test mode" (dropout off), so the
# three numbers are directly comparable.
#
# ## Which categories get confused?
# We analyse the model with the best **validation** accuracy (the test set is not used to choose).

# %%
# KEY POINT (which model we choose): the one with the best VALIDATION accuracy (the test set is not used to choose)
best_name = max(comparison_rows, key=lambda r: r["val_accuracy"])["model"]
best_model = models[best_name]
print("best model on validation:", best_name)

scores = predict(best_model, test_data)
probability, predicted = (t.cpu().numpy() for t in scores.softmax(1).max(1))
# KEY POINT (error analysis): the confusion matrix counts which category was guessed as which
matrix = confusion_matrix(test_labels, predicted, labels=range(len(CATEGORIES)))
per_class = matrix.diagonal() / matrix.sum(1) * 100

figure, axis = plt.subplots(figsize=(8, 7))
image = axis.imshow(matrix / matrix.sum(1, keepdims=True), cmap="Blues")
axis.set(title=f"Confusion matrix ({best_name}, all categories)", xlabel="predicted category", ylabel="true category")
figure.colorbar(image, ax=axis, fraction=0.046)
save_figure("confusion_matrix.png")

off_diagonal = matrix.copy()
np.fill_diagonal(off_diagonal, 0)
pairs = sorted(((off_diagonal[i, j], i, j) for i in range(len(CATEGORIES)) for j in range(len(CATEGORIES))), reverse=True)[:10]
confused_rows = [{"true": CATEGORIES[i], "guessed_as": CATEGORIES[j], "times": int(n),
                  "percent_of_true": round(float(n / matrix[i].sum() * 100), 1)} for n, i, j in pairs]
print("Most common mistakes:")
show_table(confused_rows, "confused_pairs.csv")

order = np.argsort(per_class)
extremes = [{"hardest": CATEGORIES[order[i]], "accuracy": round(float(per_class[order[i]]), 1),
             "easiest": CATEGORIES[order[-1 - i]], "accuracy ": round(float(per_class[order[-1 - i]]), 1)}
            for i in range(min(8, len(CATEGORIES) // 2))]
print()
show_table(extremes, "hardest_easiest.csv")
results["errors"] = {"best_model": best_name, "confused_pairs": confused_rows, "extremes": extremes}
save_results()

# %%
test_points = test_data[0].cpu().numpy()
test_lengths = test_data[1].cpu().numpy()
right = np.where(predicted == test_labels)[0]
wrong = np.where(predicted != test_labels)[0]
figure, axes = plt.subplots(2, 6, figsize=(12, 4.6))
for row, (title, ids) in enumerate([("correct", right), ("wrong", wrong)]):
    for column, index in enumerate(rng.choice(ids, min(6, len(ids)), replace=False)):
        text = f"{title}: {CATEGORIES[predicted[index]]} ({probability[index] * 100:.0f}%)"
        if title == "wrong":
            text += f"\ntrue: {CATEGORIES[test_labels[index]]}"
        plot_drawing(axes[row, column], test_points[index], test_lengths[index], text)
save_figure("predictions.png")

# %% [markdown]
# # Improvement: learn from half-finished drawings
# **Problem:** a model trained only on finished drawings has never seen an unfinished one, so its
# early guesses (while you are still drawing) are weak.
#
# **Our change:** during training, half of the drawings are cut off at a random place (15% to 100%)
# and re-scaled. Same architecture, optimizer, data and number of epochs as before.

# %%
# KEY POINT (our improvement): same model and settings as before, but augment=True (cut-off drawings)
models["improved"] = new_model(best_name)
histories["improved"] = train_model(models["improved"],
                                    torch.optim.Adam(models["improved"].parameters(), lr=LEARNING_RATES.get(best_name, 0.002)),
                                    EPOCHS, cosine=True, augment=True, label="improved")
torch.save(models["improved"].state_dict(), f"{OUT}/improved.pt")

# %%
FRACTIONS = [0.25, 0.5, 0.75, 1.0]
improvement_rows = []
for fraction in FRACTIONS:
    before, after = evaluate(best_model, test_data, fraction), evaluate(models["improved"], test_data, fraction)
    improvement_rows.append({"drawn": f"{int(fraction * 100)}%",
                             "before_accuracy": round(before["accuracy"], 2), "after_accuracy": round(after["accuracy"], 2),
                             "change": round(after["accuracy"] - before["accuracy"], 2),
                             "before_top3": round(before["top3"], 2), "after_top3": round(after["top3"], 2)})
show_table(improvement_rows, "improvement.csv")
results["improvement"] = {"architecture": best_name, "table": improvement_rows, "history": histories["improved"]}

fine = [0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 1.0]
figure, axis = plt.subplots(figsize=(7, 3.8))
for label, model in [(f"{best_name} (before)", best_model), (f"{best_name} + cut-off training (after)", models["improved"])]:
    axis.plot([f * 100 for f in fine], [evaluate(model, test_data, f)["accuracy"] for f in fine], marker="o", label=label)
axis.set(title="Test accuracy while the drawing is being made", xlabel="% of the drawing that is visible", ylabel="accuracy (%)")
axis.grid(alpha=0.3)
axis.legend()
save_figure("improvement.png")
save_results()

# %% [markdown]
# ## One drawing, step by step

# %%
@torch.no_grad()
def guess(model, packed, length, fraction):
    points = torch.from_numpy(packed[None]).float().to(device)
    lengths = torch.tensor([length]).to(device)
    points, lengths = cut_drawings(points, lengths, fraction)
    model.eval()
    chance, label = model(points, lengths).softmax(1).max(1)
    return CATEGORIES[label.item()], chance.item() * 100, lengths.item()


# pick drawings where both models are right at the end, so we can compare how EARLY they get there
improved_predicted = predict(models["improved"], test_data).argmax(1).cpu().numpy()
both_right = np.where((predicted == test_labels) & (improved_predicted == test_labels) & (test_lengths > 30))[0]
chosen = []
for index in rng.permutation(both_right):
    if test_labels[index] not in [test_labels[i] for i in chosen]:   # three different categories
        chosen.append(index)
    if len(chosen) == 3:
        break
figure, axes = plt.subplots(len(chosen), 4, figsize=(11, 3.5 * len(chosen)), squeeze=False)
for row, index in enumerate(chosen):
    for column, fraction in enumerate(FRACTIONS):
        old = guess(best_model, test_points[index], test_lengths[index], fraction)
        new = guess(models["improved"], test_points[index], test_lengths[index], fraction)
        plot_drawing(axes[row, column], test_points[index], old[2],
                     f"{int(fraction * 100)}% of '{CATEGORIES[test_labels[index]]}'\n"
                     f"before: {old[0]} ({old[1]:.0f}%)\nafter: {new[0]} ({new[1]:.0f}%)")
save_figure("step_by_step.png")

# %% [markdown]
# # Save everything for the demo app

# %%
# KEY POINT (saving for the demo): the weights (.pt files) and the category list are what app/server.py loads
demo_info = {"categories": CATEGORIES, "normal_model": best_name, "improved_model": best_name}
with open(f"{OUT}/labels.json", "w") as f:
    json.dump(demo_info, f)
torch.save(best_model.state_dict(), f"{OUT}/normal.pt")

# A few test drawings with this notebook's answers, to check that the demo gives the same ones.
check_ids = rng.choice(len(test_labels), min(200, len(test_labels)), replace=False)
check_data = tuple(t[torch.from_numpy(check_ids).to(device)] for t in test_data)
checks = []
normal_probabilities = predict(best_model, check_data).softmax(1).cpu().numpy()
improved_probabilities = predict(models["improved"], check_data).softmax(1).cpu().numpy()
for row, index in enumerate(check_ids):
    strokes = [[s[:, 0].astype(int).tolist(), s[:, 1].astype(int).tolist()]
               for s in strokes_of(test_points[index], test_lengths[index])]
    checks.append({"label": CATEGORIES[test_labels[index]], "strokes": strokes,
                   "normal": [round(float(p), 5) for p in normal_probabilities[row]],
                   "improved": [round(float(p), 5) for p in improved_probabilities[row]]})
with open(f"{OUT}/demo_checks.json", "w") as f:
    json.dump(checks, f)

save_results()
print("files saved:")
for name in sorted(os.listdir(OUT)):
    path = os.path.join(OUT, name)
    if os.path.isfile(path):
        print(f"  {name:32s} {os.path.getsize(path) / 1024:10.1f} KB")
print("\nDONE")
