import time
import math
import argparse

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult


class LoadingReceiver(Node):

    def __init__(self):
        super().__init__('loading_receiver')

        self.loading_complete = False

        self.subscription = self.create_subscription(
            Bool,
            '/soarm/loading_complete',
            self.loading_callback,
            10
        )

        self.get_logger().info('SOARM101 적재 완료 신호 대기 중...')

    def loading_callback(self, msg):
        if msg.data and not self.loading_complete:
            self.loading_complete = True
            self.get_logger().info('팔레트 적재 완료 신호 수신!')


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--yaw', type=float, required=True)
    args = parser.parse_args()

    rclpy.init(args=[])

    navigator = BasicNavigator()
    receiver = None

    try:
        # Nav2 활성화 대기
        navigator.waitUntilNav2Active()

        # 적재 완료 신호 수신 준비
        receiver = LoadingReceiver()

        while rclpy.ok() and not receiver.loading_complete:
            rclpy.spin_once(receiver, timeout_sec=0.1)

        if not rclpy.ok():
            return

        # 적재 완료 신호를 받으면 3초 대기
        receiver.get_logger().info('3초 후 출발합니다.')
        time.sleep(3)

        if not rclpy.ok():
            return

        # 목표 좌표 설정
        goal = PoseStamped()

        goal.header.frame_id = 'map'
        goal.header.stamp = navigator.get_clock().now().to_msg()

        goal.pose.position.x = args.x
        goal.pose.position.y = args.y

        yaw = math.radians(args.yaw)

        goal.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.orientation.w = math.cos(yaw / 2)

        # 자율주행 실행
        receiver.get_logger().info('폐기장으로 이동 시작!')
        navigator.goToPose(goal)

        while rclpy.ok() and not navigator.isTaskComplete():
            time.sleep(0.1)

        if not rclpy.ok():
            return

        result = navigator.getResult()

        if result == TaskResult.SUCCEEDED:
            print('폐기장 도착 완료!')

        elif result == TaskResult.FAILED:
            print('자율주행 실패')

        elif result == TaskResult.CANCELED:
            print('자율주행 취소')

    except KeyboardInterrupt:
        if rclpy.ok():
            navigator.cancelTask()

    finally:
        if receiver is not None:
            receiver.destroy_node()

        navigator.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()