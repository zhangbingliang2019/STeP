# STeP: Solving Scientific Video Inverse Problems with Spatiotemporal Diffusion Priors

### 📝 [Paper](https://arxiv.org/abs/2504.07549) | 🌐 [Project Page](https://zhangbingliang2019.github.io/STeP/)

**Authors:** Bingliang Zhang<sup>1,*</sup>, Zihui Wu<sup>1,*</sup>, Berthy T. Feng<sup>1</sup>, Yang Song<sup>2</sup>, Yisong Yue<sup>1</sup>, Katherine L. Bouman<sup>1</sup>

<sup>1</sup> California Institute of Technology · <sup>2</sup> Meta · * Equal contribution

![Overview of STeP](README.assets/teaser.png)

## 🔥 Introduction

STeP solves scientific video inverse problems with a learned **spatiotemporal diffusion prior**. It adds temporal layers to a pretrained latent image diffusion model, fine-tunes jointly on images and a limited number of videos, and combines the prior with an existing posterior sampler and a task-specific measurement model. The paper evaluates this approach on simulated Event Horizon Telescope observations of Sagittarius A* and on dynamic cardiac MRI.

The [project page](https://zhangbingliang2019.github.io/STeP/) compares multiple reconstructions of each simulated black hole observation and shows paired MRI results alongside an image-diffusion baseline.

## 🚀 Get Started

### 1. Prepare the environment

- python 3.8
- PyTorch 2.3
- CUDA 12.1

```
# in STeP folder

conda create -n STeP python=3.8
conda activate STeP

conda install pytorch==2.3.0 torchvision==0.18.0 pytorch-cuda=12.1 -c pytorch -c nvidia
conda install -c conda-forge pynfft

pip install -r requirements.txt
```



### 2. Download the test dataset

Run the following commands to download our test dataset:

```
# in STeP folder

gdown https://drive.google.com/uc?id=1un72wQb24yhv64S6anz7yCf81l51B9Lh -O dataset.zip
unzip dataset.zip
rm dataset.zip
```

**Note:** The original GRMHD simulation datasets used for training and evaluation are not included. The download provides 20 generated black hole videos for testing.



### 3. Solving Inverse Problem with Diffusion Posterior Sampling

Task specific configs are in folder `configs/task`.

* specify the VAE decoder and video diffusion model location
* specify the sampling hyper parameter (e.g. number MCMC steps)

By default, we will automatically download and use our pretrained models for [blackhole](https://huggingface.co/bingliangzhang00/STeP-blackhole) and [MRI](https://huggingface.co/bingliangzhang00/STeP-mri) task.



**Sample Command:**

```
python sample.py +task=[task-name] gpu=[gpu] task.target_dir=[save_dir]
```

example commands:

```
python sample.py +task=blackhole gpu=0 task.target_dir=exps/blackhole_imaging num_samples=10
python sample.py +task=mri gpu=0 task.target_dir=exps/dynamic_mri num_samples=1
```

For each selected test index, the script saves the reference, simulated observations, and `num_samples` reconstructions in a numbered subdirectory of `task.target_dir`.



### 4. Training Video Diffusion Model Prior

Training configs are in folder `configs/training`.

* prepare the required image and video dataset.
* specify the model architecture
* specify the training hyperparameters (e.g. epochs)

**Training Command:**

```
CUDA_VISIBLE_DEVICES=[index] python train.py --config-name [training-config-name]
```

example commands:

```
CUDA_VISIBLE_DEVICES=0 python train.py --config-name blackhole
CUDA_VISIBLE_DEVICES=0 python train.py --config-name mri
```

It will sequentially train:

1. an image VAE model
2. an image diffusion model
3. a spatiotemporal video diffusion model



## Citation

Please cite the TMLR paper:

```bibtex
@article{zhangstep,
    title={{STeP}: Solving Scientific Video Inverse Problems with Spatiotemporal Diffusion Priors},
    author={Bingliang Zhang and Zihui Wu and Berthy T. Feng and Yang Song and Yisong Yue and Katherine L. Bouman},
    journal={Transactions on Machine Learning Research},
}
```
