"""Demo of the RealtimeMultilineGraph widget with two synthetic channels."""

import math
import sys

import numpy as np
from PySide6 import (
    QtCore,
    QtWidgets,
)

from pythonshit.realtime_graph import RealtimeMultilineGraph

TENSION = "#2E5F8C"  # above the baseline
COMPRESSION = "#8A6420"  # below the baseline


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Real-Time PyQtGraph Plot")

        self.graph = RealtimeMultilineGraph(buffer_size=200)
        self.graph.add_channel("ch1a",title="Random Data",subtitle="Some random data, just for testing", color="#FF0000")
        self.graph.add_channel("ch1b",color="#30D158", plot_with="ch1a")
        self.graph.add_channel(
            "ch2",
            title="Partner Tension",
            fill=(TENSION, COMPRESSION),
            fill_labels=("TENSION", "COMPRESSION"),
            center_zero=True,
        )
        self.graph.add_channel("ch3a",title="Sine Waves", color="#BF5AF2")
        self.graph.add_channel("ch3b", color="#30D158", plot_with="ch3a")

        self.setCentralWidget(self.graph)

        self.phase = 0

        # Set up a timer to update the plots.
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(50)  # 50ms = 20 updates per second
        self.timer.timeout.connect(self.update_plot_data)
        self.timer.start()

    def update_plot_data(self):
        # Replace these with your data source.
        self.graph.append(
            {
                "ch1a": np.random.randint(0, 100),
                "ch1b": np.random.randint(0, 100),
                "ch2": self.sample_sin(),
                "ch3a": math.sin(self.phase),
                "ch3b": math.cos(self.phase),
            }
        )

    def sample_sin(self):
        self.phase += 0.15
        return (
            math.sin(self.phase)
            + (0.5 * math.cos(self.phase * 3))
            + (2 * math.sin(0.5 * self.phase))
        ) + (
            np.random.randint(0, 100) / 200  # jitter
        )


def main():
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
