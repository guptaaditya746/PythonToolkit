
import time
from collections import defaultdict

import psutil


class Profiler:
    """
    A simple profiler to measure time and memory usage of different parts of the pipeline.
    """

    def __init__(self):
        self.timings = defaultdict(float)
        self.memory_usages = defaultdict(float)
        self._start_times = {}
        self._start_memory = {}

    def start(self, name: str):
        """
        Start profiling for a given name.
        """
        self._start_times[name] = time.perf_counter()
        self._start_memory[name] = psutil.Process().memory_info().rss / (1024 * 1024)  # in MB

    def stop(self, name: str):
        """
        Stop profiling for a given name and record the metrics.
        """
        if name in self._start_times:
            end_time = time.perf_counter()
            end_memory = psutil.Process().memory_info().rss / (1024 * 1024)

            self.timings[name] += end_time - self._start_times[name]
            self.memory_usages[name] = max(
                self.memory_usages[name], end_memory - self._start_memory[name]
            )  # Max memory increase

            del self._start_times[name]
            del self._start_memory[name]

    def get_report(self) -> str:
        """
        Generate a report of the profiling results.
        """
        report = "\n--- Profiling Report ---\n"
        for name in sorted(self.timings.keys()):
            report += f"  {name}:\n"
            report += f"    Time: {self.timings[name]:.4f} seconds\n"
            report += f"    Memory (peak increase): {self.memory_usages[name]:.2f} MB\n"
        report += "----------------------\n"
        return report

    def reset(self):
        """
        Reset all profiling data.
        """
        self.timings.clear()
        self.memory_usages.clear()
        self._start_times.clear()
        self._start_memory.clear()
