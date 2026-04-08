import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from transformers import AutoConfig, AutoModel
from HugTSMA import HugTSMAConfig, HugTSMA
from transformers import AutoModel
import matplotlib
matplotlib.use("TkAgg")

if __name__ == '__main__':

    AutoConfig.register("TSMA", HugTSMAConfig)
    AutoModel.register(HugTSMAConfig, HugTSMA)

    model = AutoModel.from_pretrained("./PLM/TSMA-small", local_files_only=True)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    model.eval()

    df = pd.read_csv("dataset/ETT-small/ETTh2.csv")
    lookback_length = 1536

    seqs = torch.tensor(df["OT"][:lookback_length]).unsqueeze(0).float()

    prediction_length = 96
    date = torch.tensor(np.arange(lookback_length)).reshape(1, -1)

    seqs = seqs.reshape(1, -1, 1)  # (batch_size, seq_len, var_num)
    output = model(seqs, date)
    output = output[:, -prediction_length:, :]
    output = output.reshape(1, -1)
    output = output.detach().numpy()
    # output = output[:, :prediction_length]

    plt.figure(figsize=(12, 4))

    plt.plot(df["OT"][:lookback_length + prediction_length], color="limegreen", label="Groundtruth")
    plt.plot(range(lookback_length, lookback_length + prediction_length), output[0], color="tomato", label="Prediction")
    plt.plot(df["OT"][:lookback_length], color="royalblue", label="Lookback")
    plt.legend()
    plt.grid()
    plt.show()

