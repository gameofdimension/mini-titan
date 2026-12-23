# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import unittest
from unittest.mock import patch

from torchtitan.tools.utils import get_peak_flops


class TestGetPeakFlops(unittest.TestCase):
    def test_listed_devices_use_their_own_peak(self) -> None:
        # lspci finds no H100, so the device name decides.
        with patch(
            "torchtitan.tools.utils.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0, stdout=""),
        ):
            for device_name, expected in (
                ("NVIDIA H100 80GB HBM3", 989e12),
                ("NVIDIA A100-SXM4-80GB", 312e12),
                ("NVIDIA L20", 119.5e12),
            ):
                with self.subTest(device_name=device_name):
                    self.assertEqual(get_peak_flops(device_name), expected)


if __name__ == "__main__":
    unittest.main()
