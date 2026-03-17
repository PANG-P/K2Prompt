# 项目环境
python 3.12下实现，具体的包按需下载即可

# 粗分割模块
0_Segmentation 目录下主要是粗分割模块的分割网络代码，主函数在unet_model.py -> Class MultiScaleTrans()，损失函数有两部分组成，肿瘤全局语义监督和边缘监督，模块的具体介绍见论文：[*Integrating Multi-Scale Compression Attention with Edge Detection for Ultrasound Tumor Segmentation*](https://ieeexplore.ieee.org/document/10887545)

# 关键帧选择模块
1_K-Means目录下主要是基于粗分割结果的肿瘤掩码计算关键帧的代码，函数输入是存放png文件的目录（每张肿瘤掩码都是png文件）

# 关键帧提示和细分割模块
2_KeyFrame目录下主要是基于关键帧的潜在向量对非关键帧提示细化分割的代码，主函数在unet_model.py -> Class MultiScaleTrans()，函数输入由两部分组成，关键帧的粗分割结果和非关键帧原始图像，具体操作见data_loader.py
