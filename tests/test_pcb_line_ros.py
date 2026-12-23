import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pcb_line_ros
from pcb_inference import PredictionService
from pcb_line import LineController
from pcb_line_ros import TOPICS, PalletTopics


class Message:
    def __init__(self):
        self.data = None


class FakeRos:
    """Just enough of rclpy and std_msgs to see what is published and to deliver a message."""

    def __init__(self):
        self.running, self.nodes = False, []
        ros = self

        class Node:
            def __init__(self, name):
                self.name, self.publishers, self.subscriptions, self.destroyed = name, {}, {}, False

            def get_name(self):
                return self.name

            def create_publisher(self, kind, topic, qos):
                self.publishers[topic] = SimpleNamespace(kind=kind, qos=qos, sent=[])
                self.publishers[topic].publish = self.publishers[topic].sent.append
                return self.publishers[topic]

            def create_subscription(self, kind, topic, callback, qos):
                self.subscriptions[topic] = (kind, callback)

            def destroy_node(self):
                self.destroyed = True

        class Executor:
            def add_node(self, node):
                pass

            def spin_once(self, timeout_sec):
                time.sleep(timeout_sec)

        def create_node(name):
            ros.nodes.append(Node(name))
            return ros.nodes[-1]

        self.keep_signals, self.init_options = "NO", None

        def init(**options):
            ros.running, ros.init_options = True, options
        self.rclpy = SimpleNamespace(ok=lambda: ros.running, init=init,
                                     shutdown=lambda: setattr(ros, "running", False), create_node=create_node,
                                     executors=SimpleNamespace(SingleThreadedExecutor=Executor))
        self.QoSProfile = lambda **settings: SimpleNamespace(**settings)
        self.ReliabilityPolicy = SimpleNamespace(RELIABLE="reliable")
        self.DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL="transient_local")
        self.Int32, self.Bool, self.String, self.Empty = (type(n, (Message,), {}) for n in ("Int32", "Bool", "String", "Empty"))


class PalletTopicTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "pcb_line_devices.json").write_text(json.dumps(
            {"dobot": {"pallet_mm": [-6.13, -227.07, -42.34], "pallet_capacity": 5}}))
        self.pallet = self.root / ".pcb_lab/line/pallet.json"
        self.pallet.parent.mkdir(parents=True)
        self.pallet.write_text(json.dumps({"count": 4}))
        self.line = LineController(self.root, PredictionService(self.root))
        self.ros = FakeRos()
        self.topics = PalletTopics(self.line, ros=self.ros)
        self.node = self.ros.nodes[0]

    def sent(self, name):
        return [m.data for m in self.node.publishers[TOPICS[name]].sent]

    def test_topics_types_and_latched_qos(self):
        self.assertEqual(self.node.get_name(), "pcb_line")
        self.assertEqual({t: p.kind.__name__ for t, p in self.node.publishers.items()},
                         {"/pcb_line/pallet_count": "Int32", "/pcb_line/pallet_full": "Bool",
                          "/pcb_line/pallet_status": "String"})
        for publisher in self.node.publishers.values():          # a node started later gets the value at once
            self.assertEqual((publisher.qos.depth, publisher.qos.reliability, publisher.qos.durability),
                             (1, "reliable", "transient_local"))
        self.assertEqual(self.node.subscriptions[TOPICS["emptied"]][0].__name__, "Empty")
        self.assertEqual(self.ros.init_options, {"signal_handler_options": "NO"})     # Ctrl+C stays with the server

    def test_published_on_change_and_emptied_by_a_message(self):
        self.assertTrue(self.topics.publish(force=True))
        self.assertEqual((self.sent("count"), self.sent("full")), ([4], [False]))
        self.assertFalse(self.topics.publish())                  # nothing changed: nothing sent
        self.pallet.write_text(json.dumps({"count": 5}))
        self.assertTrue(self.topics.publish())
        self.assertEqual((self.sent("count")[-1], self.sent("full")[-1]), (5, True))
        status = json.loads(self.sent("status")[-1])
        self.assertEqual({k: status[k] for k in ("count", "capacity", "full", "waiting", "line_state")},
                         {"count": 5, "capacity": 5, "full": True, "waiting": False, "line_state": "IDLE"})
        # The SO-ARM took the stack away and says so on /pcb_line/pallet_emptied.
        self.node.subscriptions[TOPICS["emptied"]][1](self.ros.Empty())
        self.assertEqual(json.loads(self.pallet.read_text())["count"], 0)
        self.assertEqual((self.sent("count")[-1], self.sent("full")[-1]), (0, False))
        # While the Dobot carries a board the message is ignored, not a crash.
        self.pallet.write_text(json.dumps({"count": 3}))
        self.line.state = "DOBOT"
        self.node.subscriptions[TOPICS["emptied"]][1](self.ros.Empty())
        self.assertEqual(json.loads(self.pallet.read_text())["count"], 3)

    def test_running_threads_follow_the_pallet_and_close(self):
        self.topics.start()
        self.pallet.write_text(json.dumps({"count": 5}))
        limit = time.time() + 3
        while self.sent("count")[-1] != 5:
            self.assertLess(time.time(), limit)
            time.sleep(0.02)
        self.assertTrue(self.sent("full")[-1])
        before = len(self.sent("count"))
        time.sleep(pcb_line_ros.HEARTBEAT_S + 0.5)
        self.assertGreater(len(self.sent("count")), before)     # sent again without a change
        self.topics.close()
        self.assertTrue(self.node.destroyed)
        self.assertFalse(self.ros.running)

    def test_filling_for_a_test_while_idle_is_published_and_needs_a_pallet(self):
        from pcb_inference import InferenceError
        answer = self.line.fill_pallet()
        self.assertEqual((answer["filled_from"], answer["count"], answer["full"]), (4, 5, True))
        self.assertEqual(json.loads(self.pallet.read_text())["count"], 5)     # the next start waits at once
        self.topics.publish()
        self.assertEqual((self.sent("count")[-1], self.sent("full")[-1]), (5, True))
        (self.root / "pcb_line_devices.json").write_text(json.dumps({"dobot": {}}))
        with self.assertRaisesRegex(InferenceError, "pallet_mm"):
            self.line.fill_pallet()

    def test_without_ros_sourced_the_error_says_what_to_do(self):
        real = sys.modules.get("rclpy")
        sys.modules["rclpy"] = None
        try:
            with self.assertRaisesRegex(RuntimeError, "source /opt/ros/humble/setup.bash"):
                pcb_line_ros.load_ros()
        finally:
            if real is None:
                del sys.modules["rclpy"]
            else:
                sys.modules["rclpy"] = real


if __name__ == "__main__":
    unittest.main()
