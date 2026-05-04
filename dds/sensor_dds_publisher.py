import json
import numpy as np
import base64
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
from unitree_sdk2py.idl.default import std_msgs_msg_dds__String_

class SensorDdsPublisher:
    def __init__(self):
        self.publisher = ChannelPublisher("rt/sensors", String_)
        self.publisher.Init()
        self.msg = std_msgs_msg_dds__String_()
        print("[SensorDdsPublisher] DDS topic 'rt/sensors' initialized (Binary Optimized)")

    def publish(self, lidar_points, quat_wxyz, acc, gyro, root_pos_w=None):
        """
        Publish both sensor data via DDS.
        """
        data = self._create_data_dict(lidar_points, quat_wxyz, acc, gyro, root_pos_w)
        self._send_data(data)

    def publish_imu(self, quat_wxyz, acc, gyro, root_pos_w=None):
        """
        Publish ONLY IMU and robot position data.
        """
        data = self._create_data_dict(None, quat_wxyz, acc, gyro, root_pos_w)
        self._send_data(data)

    def _create_data_dict(self, lidar_points, quat_wxyz, acc, gyro, root_pos_w):
        lidar_b64 = ""
        if lidar_points is not None:
            mask = np.all(np.isfinite(lidar_points), axis=1)
            valid_points = lidar_points[mask].astype(np.float32)
            lidar_b64 = base64.b64encode(valid_points.tobytes()).decode('ascii')

        return {
            "lidar_b64": lidar_b64,
            "robot_pos": root_pos_w.tolist() if root_pos_w is not None else None,
            "imu": {
                "quat": quat_wxyz.tolist() if hasattr(quat_wxyz, 'tolist') else list(quat_wxyz),
                "acc": acc.tolist() if hasattr(acc, 'tolist') else list(acc),
                "gyro": gyro.tolist() if hasattr(gyro, 'tolist') else list(gyro)
            }
        }

    def _send_data(self, data):
        try:
            self.msg.data = json.dumps(data)
            self.publisher.Write(self.msg)
        except Exception as e:
            pass
