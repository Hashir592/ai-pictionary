"""The written discussion in the report. The numbers quoted here are those of the full Kaggle run
(results/results.json and results/lr_check.json); tables in the report are generated from those files."""


def discussion(r):
    return {
        "summary": (
            "We built a system that recognises a drawing from its pen strokes **while it is being drawn**. On "
            "500,000 Quick, Draw! drawings of 100 categories, a small LSTM baseline reached 83.25% test accuracy. "
            "A BiLSTM and a Transformer encoder, each with about 1.23 million parameters, both reached about 90% "
            "(top-3: 97.8%). Our improvement, training also on randomly cut-off drawings, raised accuracy on "
            "**half-finished drawings from 32.4% to 61.9%** with practically no change on finished ones. The final "
            "model runs live on an ordinary laptop without a GPU."),

        "gpu_time": ("About 4.6 hours for the main notebook and 1.5 hours for the learning-rate follow-up "
                     "(free Kaggle quota; one of the two T4 GPUs was used)"),

        "baseline": (
            "The baseline is far better than random guessing (1%) with only 82 thousand parameters, so the stroke "
            "sequence carries a lot of information. Its training and validation curves stay close and flatten near "
            "84-86%: a **mild underfitting** sign, because the model is too small for 100 categories. This is the "
            "reason for trying larger models in Experiment 4."),

        "optimizers": (
            "**Convergence speed:** Adam passed 50% validation accuracy in the 1st epoch (67.6%), momentum in the "
            "2nd and plain SGD only in the 3rd. After one epoch plain SGD had reached just 8.4%. With smaller "
            "learning rates SGD stayed at a loss of 4.60 = ln(100), which means it was still guessing at random.\n"
            "**Final performance:** Adam 89.72%, momentum 89.37%, SGD 86.03%.\n"
            "**Stability:** with the chosen rates all three loss curves fall smoothly. Adam's validation loss "
            "stops improving at epoch 9-10 while its training loss keeps falling, the first sign of a gap.\n"
            "**Why they differ:** SGD uses only the gradient of the current batch with one step size for every "
            "weight. Momentum (0.9) keeps a running sum of past gradients, so steps that agree add up (faster) and "
            "noisy ones cancel (smoother). Adam also divides by a running estimate of each gradient's size, so "
            "weights with very small gradients, common in recurrent networks, still move."),

        "lr_check": (
            "Three lessons. **SGD** was held back by its learning rate: at 3.0 it reaches 88.68% instead of "
            "86.03%, closing most of the gap. **Momentum** improves only a little (89.76%). **Adam at 0.01** wins "
            "the 1-epoch test (78.7%) but becomes unstable at epoch 4 and ends at 3%. So a 1-epoch search favours "
            "rates that can be too high, and stability must be checked on the full curve. With the best stable "
            "rate for each, momentum and Adam are equal (about 89.7%) and SGD is about 1 point behind; Adam stays "
            "our choice because it gets there fast without needing an unusually large rate."),

        "speed": (
            "**Why the GPU is faster:** training is mostly large matrix multiplications. A T4 has 2,560 cores and "
            "very fast memory and processes the whole batch of 256 drawings in parallel, while PyTorch used only 2 "
            "CPU threads here. The GPU was busy 98-100% of the time during training.\n"
            "**Why the two models differ:** the BiLSTM gains more (107x) than the Transformer (37x). A likely "
            "reason is that an LSTM works through 128 small steps, which a CPU does poorly, but the GPU has a "
            "highly optimised LSTM routine that also skips padding. The Transformer's few big matrix "
            "multiplications already suit a CPU better, and on the GPU it still processes all 128 positions, "
            "padding included, although a typical drawing has about 41 points."),

        "comparison": (
            "**Accuracy:** both large models gain about 7 points over the baseline. The BiLSTM (90.31%) and the "
            "Transformer (90.23%) are **practically equal**: 0.08 points is about 60 of 75,000 test drawings, "
            "smaller than what a different random seed could change.\n"
            "**Computational cost:** per epoch the BiLSTM needed 143 s and the Transformer 218 s; peak GPU memory "
            "was 1.1 GB against 3.3 GB. For a single drawing on a CPU the Transformer is faster (5.3 ms against "
            "8.6 ms). The LSTM is by far the cheapest (7 s per epoch, 2 ms).\n"
            "**Strengths and limitations:** the BiLSTM uses the stroke order naturally and is economical, but "
            "must work step by step. The Transformer is parallel and links far points directly, but its cost "
            "grows with the square of the length and it pays for padding. Its advantage is small here because "
            "our sequences are short.\n"
            "**Selection:** we chose the **BiLSTM** (rule fixed in advance: best validation accuracy). It also "
            "trains faster and needs less memory, and 8.6 ms per guess is instant for a live demo. Learning rates "
            "were not searched separately for each architecture, so a better tuned model could change this close "
            "result."),

        "generalisation": (
            "**LSTM:** small gap (3 points) and low training accuracy: slight underfitting. **BiLSTM and "
            "Transformer:** training reaches 97-98% while validation stops near 90%, a gap of 7-8 points: "
            "**mild overfitting**. Their validation loss is flat in the last epochs and does not climb, and we keep "
            "the weights of the best validation epoch, so it does no harm to the test result. Validation and test "
            "accuracy agree closely for all models, so the split is sound."),

        "errors": (
            "The mistakes are the ones a person would make. The most confused pairs mean almost the same thing or "
            "have the same shape: cup and coffee cup, face and smiley face, bird and duck, shark and dolphin, "
            "hammer and axe. Animals such as dog (59.6%), bird and frog are hardest because people draw them in "
            "many ways; objects with a fixed shape such as ladder (99.1%), hamburger and envelope are easiest. "
            "Several wrong examples above are hard even for a human."),

        "improvement": (
            "The improvement works where it was meant to. With only a quarter of the drawing visible, accuracy "
            "rises from 7.3% to 30.9% (top-3 from 17.5% to 54.8%); at half it nearly doubles, from 32.4% to "
            "61.9%; at three quarters it gains 9.5 points. On finished drawings it is unchanged (90.31% to "
            "90.26%). Validation loss was also slightly lower (0.313 against 0.324), as the cut drawings act as "
            "extra data. It costs nothing at run time: same model, same size, same speed. Not every single "
            "drawing improves (see the elephant above), and 'part visible' means share of points, not of time."),

        "demo": (
            "On 200 test drawings the demo's models give the same probabilities as the Kaggle notebook (largest "
            "difference 0.000005). Sending those drawings through the whole demo path, including our own "
            "simplification of the points, gives 89.5% accuracy and 97% top-3 with the improved model. With only "
            "the first half of each drawing sent through the demo, the normal model gets 28.5% and the improved "
            "model 59.5%, so the improvement holds in real use. The "
            "screenshots show examples chosen to illustrate the difference between the two models."),

        "conclusion": (
            "Reading drawings as stroke sequences works well: about 90% accuracy on 100 categories with models of "
            "1.2 million parameters. The BiLSTM and the Transformer were equally accurate, and we selected the "
            "BiLSTM for its lower training cost. Adam and SGD with momentum learned much faster than plain SGD, "
            "and too large a learning rate made Adam collapse. The GPU trained 37 to 107 times faster than the "
            "CPU. Most importantly, our simple change of training on half-finished drawings made the system much "
            "better at guessing early, which is the point of Pictionary. Next steps would be all 345 categories, "
            "an 'I am not sure yet' answer, and repeated runs with several seeds."),

        "kaggle_shots": {
            "baseline": [("baseline_log.png", "Kaggle output: training the baseline", 9.5)],
            "optimizers": [("optimizer_table.png", "Kaggle output: optimizer results", 16.5)],
            "speed": [("cpu_gpu.png", "Kaggle output: CPU and GPU timing", 12),
                      ("nvidia_smi.png", "Kaggle output: nvidia-smi captured while training was running "
                                         "(GPU 0 at 100%, used by our Python process)", 12)],
            "comparison": [("comparison.png", "Kaggle output: comparison of the three models", 17)],
            "improvement": [("improvement.png", "Kaggle output: before and after the improvement", 10.5)],
        },

        "demo_shots": [
            ("demo_house_half.png", "Half-drawn house: the improved model says house, the normal one says door", 11.5),
            ("demo_guitar_half.png", "Half-drawn guitar: only the improved model knows already", 11.5),
            ("demo_game.png", "Game mode: the AI guessed the requested word", 11.5),
        ],
    }
