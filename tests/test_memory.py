import os
import subprocess
import sys
import unittest

LIMIT_KIB = 320 * 1024


class MemoryTest(unittest.TestCase):
    def test_peak_rss_under_320_mib_over_120_rounds(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(
            [sys.executable, "-m", "workbench.train",
             "--rounds", "120", "--processes", "--dual-core", "--report-rss"],
            cwd=root, capture_output=True, text=True, timeout=600)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        metrics = {}
        for line in proc.stdout.splitlines():
            if "=" in line:
                key, _, value = line.partition("=")
                metrics[key.strip()] = value.strip()
        self.assertEqual(metrics.get("ROUNDS"), "120")
        self_kib = int(metrics["PEAK_RSS_SELF_KIB"])
        child_kib = int(metrics["PEAK_RSS_CHILD_KIB"])
        self.assertLess(self_kib, LIMIT_KIB,
                        "主进程峰值 RSS %d KiB 超限" % self_kib)
        self.assertLess(child_kib, LIMIT_KIB,
                        "子进程峰值 RSS %d KiB 超限" % child_kib)


if __name__ == "__main__":
    unittest.main()
