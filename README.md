# Environment
Implemented in Python 3.12. The specific packages can be downloaded as needed. 

# Coarse Segmentation Module
The contents in the 0_Segmentation directory mainly consist of the segmentation network code for the coarse segmentation module. The main function is located in unet_model.py -> Class MultiScaleTrans(). The loss function is composed of two parts: global semantic supervision of the tumor and edge supervision. For a detailed introduction of the module, please refer to the paper: [*Integrating Multi-Scale Compression Attention with Edge Detection for Ultrasound Tumor Segmentation*](https://ieeexplore.ieee.org/document/10887545) 

# Keyframe Selection Module
The main code for calculating the keyframes based on the coarse segmentation results is located in the 1_K-Means directory. The function input is the directory containing the png files (each tumor mask is a png file) 

# Keyframe Prompt and Fine Segmentation Module
The main content in the 2_KeyFrame directory is the code for refining the segmentation of non-keyframes based on potential vectors from keyframes. The main function is located in unet_model.py -> Class MultiScaleTrans(). The input of the function consists of two parts: the coarse segmentation result of keyframes and the original image of non-keyframes. The specific operation can be found in data_loader.py.
