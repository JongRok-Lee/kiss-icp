#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import threading
import struct

class PointTimestampPlotter(Node):
    def __init__(self):
        super().__init__('point_timestamp_plotter')
        
        # 포인트 클라우드 구독자 생성
        self.subscription = self.create_subscription(
            PointCloud2,
            '/ouster/points',  # 포인트 클라우드 토픽명 (필요에 따라 변경)
            self.pointcloud_callback,
            10
        )
        
        # 플롯 관련 설정
        self.fig, (self.ax1) = plt.subplots(1, 1, figsize=(12, 10))
        
        # 첫 번째 서브플롯: 개별 포인트 타임스탬프
        self.ax1.set_xlabel('Point Index')
        self.ax1.set_ylabel('Timestamp')
        self.ax1.set_title('Timestamp Distribution')
        self.ax1.grid(True)

    def pointcloud2_to_t_array(self, cloud_msg):
        # PointCloud2를 generator로 변환
        timestamp_list = []
        for point in pc2.read_points(cloud_msg, field_names=("t"), skip_nans=True):
            timestamp_list.append([point[0]])

        return np.array(timestamp_list, dtype=np.float32)

    def pointcloud_callback(self, msg):
        # get msg to numpy array using the fields
        timestamp_array = self.pointcloud2_to_t_array(msg)
        
        max_t, min_t = np.max(timestamp_array), np.min(timestamp_array)
        normalized_timestamp_array = (timestamp_array - min_t) / (max_t - min_t)

        # plot the timestamp array
        self.ax1.plot(normalized_timestamp_array)
        plt.show()
        

def main(args=None):
    rclpy.init(args=args)
    
    try:
        node = PointTimestampPlotter()
        
        # 노드 실행
        rclpy.spin(node)
        
    except KeyboardInterrupt:
        print('\n프로그램이 사용자에 의해 중단되었습니다.')
    except Exception as e:
        print(f'오류 발생: {str(e)}')
    finally:
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
