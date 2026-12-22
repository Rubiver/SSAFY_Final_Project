"""ROS 2 topics for the defective-board pallet, for the transport (SO-ARM) on another computer.

Published (latched: a node that starts later still gets the current value at once):
  /pcb_line/pallet_count   std_msgs/Int32   boards on the pallet
  /pcb_line/pallet_full    std_msgs/Bool    true at pallet_capacity boards: the transport may start
  /pcb_line/pallet_status  std_msgs/String  JSON: count, capacity, full, waiting, line_state, updated_at
Subscribed:
  /pcb_line/pallet_emptied std_msgs/Empty   the stack was taken away: count from zero, the line goes on

Only std_msgs, so nothing has to be built. Run the dashboard with --ros after sourcing ROS 2:
  source /opt/ros/humble/setup.bash && python pcb_dashboard.py serve --ros
"""
import json
import threading
from types import SimpleNamespace

TOPICS = {"count": "/pcb_line/pallet_count", "full": "/pcb_line/pallet_full",
          "status": "/pcb_line/pallet_status", "emptied": "/pcb_line/pallet_emptied"}
POLL_S = 0.2           # how often the pallet is looked at; a change is published at once
HEARTBEAT_S = 1.0      # published again this often even without a change


def load_ros():
    """rclpy and the message types, or a clear error when ROS 2 is not sourced."""
    try:
        import rclpy
        import rclpy.executors
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool, Empty, Int32, String
    except ImportError as error:
        raise RuntimeError("rclpy를 불러오지 못했습니다. 먼저 'source /opt/ros/humble/setup.bash'를 실행한 같은 "
                           f"터미널에서 서버를 켜세요 ({error}).") from error
    try:
        from rclpy.signals import SignalHandlerOptions
        keep_signals = SignalHandlerOptions.NO
    except ImportError:                           # older than Humble
        keep_signals = None
    return SimpleNamespace(rclpy=rclpy, keep_signals=keep_signals, QoSProfile=QoSProfile, DurabilityPolicy=DurabilityPolicy,
                           ReliabilityPolicy=ReliabilityPolicy, Bool=Bool, Empty=Empty, Int32=Int32, String=String)


class PalletTopics:
    """Publishes the line's pallet and empties it on /pcb_line/pallet_emptied."""

    def __init__(self, line, ros=None, node_name="pcb_line"):
        self.line, self.ros = line, ros or load_ros()
        ros = self.ros
        if not ros.rclpy.ok():
            # Ctrl+C must reach the dashboard, which stops the robots; rclpy would take it otherwise.
            if getattr(ros, "keep_signals", None) is not None:
                ros.rclpy.init(signal_handler_options=ros.keep_signals)
            else:
                ros.rclpy.init()
        self.node = ros.rclpy.create_node(node_name)
        latched = ros.QoSProfile(depth=1, reliability=ros.ReliabilityPolicy.RELIABLE,
                                 durability=ros.DurabilityPolicy.TRANSIENT_LOCAL)
        self.publishers = {"count": self.node.create_publisher(ros.Int32, TOPICS["count"], latched),
                           "full": self.node.create_publisher(ros.Bool, TOPICS["full"], latched),
                           "status": self.node.create_publisher(ros.String, TOPICS["status"], latched)}
        self.node.create_subscription(ros.Empty, TOPICS["emptied"], self._emptied, 10)
        self.stop_event, self.last, self.threads = threading.Event(), None, []
        self.lock = threading.Lock()            # the watcher and the subscription both publish

    def start(self):
        self.publish(force=True)
        for target, name in ((self._spin, "ros-spin"), (self._watch, "ros-pallet")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self.threads.append(thread)
        print(f"ROS 2 노드 /{self.node.get_name()}: {TOPICS['count']}, {TOPICS['full']}, {TOPICS['status']} 발행, "
              f"{TOPICS['emptied']} 구독", flush=True)
        return self

    def publish(self, force=False):
        with self.lock:
            return self._publish(force)

    def _publish(self, force):
        pallet = self.line.pallet()
        key = (pallet["count"], pallet["capacity"], pallet["full"], pallet["waiting"], pallet["line_state"])
        if not force and key == self.last:
            return False
        self.last = key
        count, full, status = self.ros.Int32(), self.ros.Bool(), self.ros.String()
        count.data, full.data, status.data = int(pallet["count"]), bool(pallet["full"]), json.dumps(pallet, ensure_ascii=False)
        self.publishers["count"].publish(count)
        self.publishers["full"].publish(full)
        self.publishers["status"].publish(status)
        return True

    def _emptied(self, _message):
        try:
            emptied = self.line.empty_pallet()["emptied"]
            print(f"[ROS] {TOPICS['emptied']} 수신: 팔레트 비움 ({emptied}장 반출)", flush=True)
        except Exception as error:                # e.g. the Dobot is carrying a board right now
            print(f"[ROS] {TOPICS['emptied']} 무시: {error}", flush=True)
        self.publish(force=True)

    def _watch(self):
        waited = 0.0
        while not self.stop_event.wait(POLL_S):
            waited += POLL_S
            try:
                if self.publish(force=waited >= HEARTBEAT_S) or waited >= HEARTBEAT_S:
                    waited = 0.0
            except Exception as error:
                print(f"[ROS] 팔레트 상태 발행 실패: {error}", flush=True)

    def _spin(self):
        executor = self.ros.rclpy.executors.SingleThreadedExecutor()
        executor.add_node(self.node)
        while not self.stop_event.is_set() and self.ros.rclpy.ok():
            executor.spin_once(timeout_sec=0.1)

    def close(self):
        self.stop_event.set()
        for thread in self.threads:
            thread.join(2)
        self.node.destroy_node()
        if self.ros.rclpy.ok():
            self.ros.rclpy.shutdown()
