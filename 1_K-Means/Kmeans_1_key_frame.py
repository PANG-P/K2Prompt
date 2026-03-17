import os
import cv2
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from collections import defaultdict


def calculate_centroid(mask):
    """计算给定mask的重心"""
    y_indices, x_indices = np.where(mask > 0)  # 找到白色区域的位置
    if len(y_indices) == 0 or len(x_indices) == 0:
        return None  # 如果没有白色区域，返回None

    # 计算重心
    centroid_x = np.mean(x_indices)
    centroid_y = np.mean(y_indices)

    return centroid_x, centroid_y


def perform_clustering(centroids, n_clusters=2):
    """使用K-Means进行聚类"""
    valid_centroids = np.array([c for c in centroids if c is not None])

    if len(valid_centroids) == 0:
        return None  # 如果没有有效的重心，返回None

    # 使用K-Means进行聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    kmeans.fit(valid_centroids)

    return kmeans


def get_majority_cluster_center(kmeans, centroids):
    """获取拥有最多成员的类的中心"""
    labels = kmeans.labels_
    label_counts = np.bincount(labels)

    # 找到拥有最多成员的类的索引
    majority_label = np.argmax(label_counts)

    # 获取该类的中心
    cluster_centers = kmeans.cluster_centers_
    majority_center = cluster_centers[majority_label]

    return majority_center


def calculate_confidence(centroid, reference_point):
    """计算置信度"""
    if centroid is None or reference_point is None:
        return 0  # 没有重心或参考点的情况

    # 计算距离
    distance = np.sqrt((centroid[0] - reference_point[0]) ** 2 + (centroid[1] - reference_point[1]) ** 2)

    # 置信度可以定义为反比于距离，距离越小置信度越高
    confidence = 1 / (1 + distance)  # 使置信度在0到1之间
    return confidence


def main(directory_path, n_clusters=3):
    """主函数，处理所有病人视频帧"""

    # 检查目录是否存在
    if not os.path.exists(directory_path):
        print("指定的目录不存在！")
        return

    # 使用 defaultdict 按病人编码存储图像文件和重心
    patient_data = defaultdict(list)


    # 读取目录中的所有图像文件
    for filename in sorted(os.listdir(directory_path)):

        file_path = os.path.join(directory_path, filename)

        # 检查文件格式并提取病人编码
        if filename.endswith('.png'):
            patient_code = filename.split('_')[0]  # 提取病人编码
            mask = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)

            if mask is None:
                print(f"无法读取图像: {file_path}")
                continue

            # 计算重心
            centroid = calculate_centroid(mask)
            patient_data[patient_code].append((filename, centroid))  # 存储文件名和重心
    
    # start =time.time()

    # 为每个病人进行处理
    results = {}
    with open("sin_val_label.txt", 'w') as f:
        for patient_code, frames in patient_data.items():
            centroids = [frame[1] for frame in frames]
            filenames = [frame[0] for frame in frames]

            # 进行聚类分析
            kmeans = perform_clustering(centroids, n_clusters)

            if kmeans is None:
                print(f"{patient_code} 的聚类失败，可能没有有效的重心。")
                continue

            # 选择最大类的中心作为参考点
            reference_point = get_majority_cluster_center(kmeans, centroids)

            # 根据参考点计算每个mask的置信度
            confidences = []
            for centroid in centroids:
                confidence = calculate_confidence(centroid, reference_point)
                confidences.append(confidence)

            # 找到置信度最高的帧索引
            max_confidence_index = np.argmax(confidences)

            # 存储结果
            results[patient_code] = {
                'index': max_confidence_index,
                'filename': filenames[max_confidence_index],
                'confidence': confidences[max_confidence_index]
            }

            print(
            f"病人编码: {patient_code}, 置信度最高的帧索引: {max_confidence_index}, 文件名: {filenames[max_confidence_index]}, 置信度: {confidences[max_confidence_index]}")


# 使用示例
if __name__ == "__main__":
    image_directory = "xxx"    # pred结果目录
    main(image_directory, n_clusters=3)  