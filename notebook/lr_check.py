# %% [markdown]
# # Follow-up check for Experiment 2: were the learning rates high enough?
# In the main notebook every optimizer did best with the **largest** learning rate we tried.
# So here we try one step higher for each. Same data, split, model, seed and batch size
# (all the cells above are copied from the main notebook).

# %%
def make_optimizer(name, parameters, lr):
    if name == "SGD":
        return torch.optim.SGD(parameters, lr=lr)
    if name == "SGD + momentum":
        return torch.optim.SGD(parameters, lr=lr, momentum=0.9)
    return torch.optim.Adam(parameters, lr=lr)


CHOSEN = {"SGD": 1.0, "SGD + momentum": 0.3, "Adam": 0.003}     # picked by the main notebook
HIGHER = {"SGD": 3.0, "SGD + momentum": 1.0, "Adam": 0.01}

check = {"rows": [], "histories": {}}
for name in HIGHER:
    one_epoch = {}
    for lr in (CHOSEN[name], HIGHER[name]):
        model = new_model("BiLSTM")
        history = train_model(model, make_optimizer(name, model.parameters(), lr), 1, label=f"[check] {name} lr={lr}")
        one_epoch[lr] = history[-1]
        check["rows"].append({"optimizer": name, "learning_rate": lr,
                              "val_loss": round(history[-1]["val_loss"], 4),
                              "val_accuracy": round(history[-1]["val_accuracy"], 2)})
    # Only if the higher rate wins the 1-epoch test do we train it for the full 10 epochs.
    if one_epoch[HIGHER[name]]["val_loss"] < one_epoch[CHOSEN[name]]["val_loss"]:
        model = new_model("BiLSTM")
        check["histories"][name] = train_model(model, make_optimizer(name, model.parameters(), HIGHER[name]),
                                               OPTIMIZER_EPOCHS, label=f"{name} lr={HIGHER[name]}")
    with open(f"{OUT}/lr_check.json", "w") as f:
        json.dump(check, f, indent=1)

print()
show_table(check["rows"], "lr_check.csv")
for name, history in check["histories"].items():
    print(f"{name} with lr={HIGHER[name]}: final validation accuracy {history[-1]['val_accuracy']:.2f}%")
print("\nDONE")
