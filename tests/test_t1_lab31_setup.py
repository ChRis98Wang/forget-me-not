"""Installer checks that need no GPU, dependencies, network or real virtualenv."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import t1_lab31 as lab


class LabSetupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "lab"
        self.marker = self.dest / ".t1-lab31"
        for cm in (patch.object(lab, "VENV", self.dest),
                   patch.object(lab.shutil, "which", return_value="/bin/uv"),
                   patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-cafe", "PYTHONPATH": "/old",
                                           "UV_TARGET": "/old", "VIRTUAL_ENV": "/old"}),
                   redirect_stdout(StringIO())):
            cm.__enter__()
            self.addCleanup(cm.__exit__, None, None, None)

    def test_cuda_and_lab_driver_thresholds_are_distinct(self):
        for value in ("", "580", "579.99.99", "580.65.05", "abc", "580.6broken"):
            with self.assertRaises(ValueError):
                lab.driver_mode(value)
        for value in ("580.65.06", "580.159", "590.77.11", "595.58.02"):
            self.assertEqual(lab.driver_mode(value), "experimental-580")
        for value in ("595.58.03", "600.01.01"):
            self.assertEqual(lab.driver_mode(value), "official")

    @patch("platform.system", return_value="Linux")
    @patch("platform.machine", return_value="x86_64")
    @patch("subprocess.check_output", return_value="580.95.05\n580.95.05\n")
    def test_doctor_multi_gpu(self, smi, *_):
        self.assertEqual(lab.inspect_host(), "experimental-580")
        smi.return_value = ""
        with self.assertRaises(ValueError):
            lab.inspect_host()

    @patch("subprocess.run")
    def test_experimental_requires_opt_in(self, run):
        with self.assertRaisesRegex(ValueError, "--experimental-580"):
            lab.install("experimental-580", False)
        self.assertFalse(self.dest.exists())
        run.assert_not_called()

    @patch("subprocess.run")
    def test_reject_foreign_env_or_symlink(self, run):
        self.dest.mkdir()
        with self.assertRaises(ValueError):
            lab.install("official", False)
        self.dest.rmdir()
        self.dest.symlink_to(self.dest.parent)
        with self.assertRaises(ValueError):
            lab.install("official", False)
        run.assert_not_called()

    def mock_uv(self, cmd, **kwargs):
        self.assertTrue(kwargs["check"])
        if cmd[1] == "venv":
            (self.dest / "bin").mkdir(parents=True)
            (self.dest / "bin/python").touch()
            (self.dest / "pyvenv.cfg").touch()

    @patch("subprocess.run")
    def test_installer_and_gpu_probe_use_isolated_interpreter(self, run):
        run.side_effect = self.mock_uv
        lab.install("experimental-580", True)
        self.assertEqual(self.marker.read_text(), "experimental-580")
        cmd = run.call_args_list[1].args[0]
        self.assertIn("isaaclab==3.1.0", cmd)
        self.assertIn("cu130", cmd)
        self.assertNotIn("optix", " ".join(cmd))
        python = str(self.dest / "bin/python")
        self.assertEqual(cmd[cmd.index("--python")+1], python)
        lab.probe("experimental-580")
        self.assertEqual(run.call_args.args[0][:2], [python, "-I"])
        for call in run.call_args_list:
            env = call.kwargs["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-cafe")
            self.assertFalse({"PYTHONPATH", "UV_TARGET", "VIRTUAL_ENV"} & env.keys())

    @patch("subprocess.run")
    def test_failed_install_and_driver_downgrades_block_probe(self, run):
        def fail_install(cmd, **kwargs):
            self.mock_uv(cmd, **kwargs)
            if cmd[1] == "pip":
                raise subprocess.CalledProcessError(1, cmd)
        run.side_effect = fail_install
        with self.assertRaises(subprocess.CalledProcessError):
            lab.install("official", False)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            lab.probe("official")
        run.side_effect = self.mock_uv
        lab.install("official", False)
        with self.assertRaisesRegex(ValueError, "--experimental"):
            lab.probe("experimental-580")

    @patch("subprocess.run")
    def test_need_one_selected_device(self, run):
        for mask in ("", "-1", "4,6"):
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask}):
                with self.assertRaisesRegex(ValueError, "CUDA_VISIBLE_DEVICES"):
                    lab.probe("official")
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
