# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, Imu, PointField
from std_msgs.msg import Header
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
import threading

def create_point_cloud2(header, points):
    """
    Create a PointCloud2 message from a numpy array of points.
    points: [N, 3] numpy array
    """
    fields = [
        PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    
    # Filter out points that are too far (inf)
    mask = np.all(np.isfinite(points), axis=1)
    points_filtered = points[mask]
    
    data = points_filtered.astype(np.float32).tobytes()
    
    return PointCloud2(
        header=header,
        height=1,
        width=len(points_filtered),
        is_dense=False,
        is_bigendian=False,
        fields=fields,
        point_step=12,
        row_step=12 * len(points_filtered),
        data=data
    )

class SensorRosPublisher(Node):
    def __init__(self):
        # Initialize rclpy if not already initialized
        if not rclpy.ok():
            rclpy.init()
            
        super().__init__('isaac_sensor_publisher')
        
        # QoS Profile: Reliable, Volatile (as requested)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            depth=10
        )
        
        self.lidar_pub = self.create_publisher(PointCloud2, '/livox/lidar', qos)
        self.imu_pub = self.create_publisher(Imu, '/g1pilot/imu', qos)
        
        print("[SensorRosPublisher] ROS 2 topics initialized:")
        print("  - /livox/lidar (sensor_msgs/PointCloud2)")
        print("  - /g1pilot/imu (sensor_msgs/Imu)")
        
        # Spin in a separate thread to handle callbacks if needed
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self)
        self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin_thread.start()

    def publish_lidar(self, points, frame_id="world"):
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = frame_id
        
        # points expected as [N, 3]
        pc2_msg = create_point_cloud2(header, points)
        self.lidar_pub.publish(pc2_msg)
        
    def publish_imu(self, quat_wxyz, acc, gyro, frame_id="world"):
        msg = Imu()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        
        # quat_wxyz: [w, x, y, z] -> msg: [x, y, z, w]
        msg.orientation.x = float(quat_wxyz[1])
        msg.orientation.y = float(quat_wxyz[2])
        msg.orientation.z = float(quat_wxyz[3])
        msg.orientation.w = float(quat_wxyz[0])
        
        msg.linear_acceleration.x = float(acc[0])
        msg.linear_acceleration.y = float(acc[1])
        msg.linear_acceleration.z = float(acc[2])
        
        msg.angular_velocity.x = float(gyro[0])
        msg.angular_velocity.y = float(gyro[1])
        msg.angular_velocity.z = float(gyro[2])
        
        self.imu_pub.publish(msg)

    def shutdown(self):
        self.destroy_node()
        rclpy.shutdown()
