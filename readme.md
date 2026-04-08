# 🚀 TSMA

![Python](https://img.shields.io/badge/Python-3.9-blue.svg?style=flat-square&logo=python)
![CUDA](https://img.shields.io/badge/CUDA-12.8-green.svg?style=flat-square&logo=nvidia)

## 🛠️ Usage

### 🔧 1. Environmental Preparation

To install the required Python dependencies, run the following command:

```bash
pip install -r requirements.txt
```

**📦 Conda Environment (Recommended for Reproducibility)**

For reproducibility, we have also packaged the Conda environment. You can [[Download Here]](https://drive.google.com/file/d/1ZCknTbkJqgMasXHrp-hycKx5zJqWwZJi/view?usp=sharing&authuser=2) and extract it to your Conda environments directory: `tar -xzf TSMA.tar.gz -C ~/.conda/envs/`

> ⚠️ **Note:** The experiments were conducted using **Python 3.9** and ​**CUDA 12.8**​. Other versions may be compatible but have not been officially tested.

### 📊 2. Download Datasets

Please download and extract the necessary data into the `./dataset` directory.

* **Supervised Training:** Datasets are provided by [TSLib](https://github.com/thuml/Time-Series-Library).
  👉 [[Download Datasets]](https://cloud.tsinghua.edu.cn/f/4d83223ad71047e28aec/)

### 🏃‍♂️ 3. Training

Once the environment is set up and the datasets are ready, you can start the training process by running:

```
python run.py --config config/short-term/ETTh1.yaml
```

## 🎯 Quick Reproduction

To quickly reproduce the results without training, [download](https://drive.google.com/file/d/1tgjSUiwq9IGXsiNQVxPBbR27pSbmjg4E/view?usp=sharing) and place the checkpoints in the `./checkpoints` directory.

Then, update the config file (e.g., `config/short-term/ETTh1.yaml`):

- Set `is_training` to `0`
- Uncomment `test_dir`

Then, run the script:

```
python run.py --config config/short-term/ETTh1.yaml
```

## 🙏 Acknowledgements

We would like to express our gratitude to [TSLib](https://github.com/thuml/Time-Series-Library) for their open-source contributions.

## 📑 Citation

If you find this repository useful, please consider citing our work:

```bibtex

```

