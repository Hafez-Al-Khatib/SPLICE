import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from splice_common import peak_rss_bytes  # noqa: E402


class PeakRssTests(unittest.TestCase):
    def test_unix_uses_os_high_water_mark_not_current_psutil_rss(self):
        resource = SimpleNamespace(RUSAGE_SELF=0, getrusage=lambda _: SimpleNamespace(ru_maxrss=1234))
        psutil = SimpleNamespace(Process=lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=123)))
        for platform, scale in (("linux", 1024), ("darwin", 1)):
            with self.subTest(platform=platform), patch.object(sys, "platform", platform), \
                    patch.dict(sys.modules, resource=resource, psutil=psutil):
                self.assertEqual(peak_rss_bytes(), 1234 * scale)
