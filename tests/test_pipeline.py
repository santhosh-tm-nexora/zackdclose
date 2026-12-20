import base64
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from config import FFMPEG
from omni import Session, metered
from pipeline import parser, process
from test_direction import verify_fixture
from zackdclose.media import run, probe
from zackdclose.planning import read_json, write_json
from zackdclose.timeline import partition


class PipelineTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory(prefix="short test ")
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.args = parser().parse_args(["--resume","abc","--approve-spend","--max-usd","20"])
        self.client = Mock()

    def call(self):
        return Session(self.folder,self.args,self.client).call("draft","sample",[],self.folder/"out.mp4","360p",3)

    def test_caps_upload_and_ambiguity(self):
        self.args.max_usd = D("0.01")
        with self.assertRaisesRegex(ValueError,"Cap exceeded"):
            self.call()
        with self.assertRaisesRegex(ValueError,"upload"):
            Session(self.folder,self.args,self.client).call("draft","sample",[Path("missing")],
                self.folder/"out.mp4","360p",3)
        self.client.interactions.create.assert_not_called()
        self.args.max_usd = D(10)
        self.client.interactions.create.side_effect = TimeoutError()
        with self.assertRaises(ValueError):
            self.call()
        with self.assertRaisesRegex(ValueError,"Unconfirmed"):
            self.call()
        self.client.interactions.create.assert_called_once()

    def test_pending_resume_unknown_usage(self):
        self.client.interactions.create.return_value = SimpleNamespace(id="abc",status="pending")
        self.client.interactions.get.side_effect = TimeoutError()
        with patch("omni.time.sleep"), self.assertRaises(ValueError):
            self.call()
        self.client.interactions.get.side_effect = None
        self.client.interactions.get.return_value = SimpleNamespace(status="completed",usage=None,
            output_video=SimpleNamespace(data="YWJj"))
        with patch("omni.probe"):
            self.call()
            self.call()
        self.client.interactions.create.assert_called_once()
        self.assertEqual(Session(self.folder,self.args).committed(),
                         (D(518)*D("1.50")+3*1931*12)*D("1.25")/1_000_000)

    def test_failed(self):
        self.client.interactions.create.return_value = SimpleNamespace(id="abc",status="failed",usage=None)
        for _ in range(2):
            with self.assertRaises(ValueError):
                self.call()
        self.client.interactions.create.assert_called_once()

    def test_metering_and_grouping(self):
        usage = dict(total_input_tokens=100,total_output_tokens=21,total_thought_tokens=1,
                     output_tokens_by_modality=[dict(modality="video",tokens=20)])
        self.assertEqual(metered(usage), D("0.000408"))
        beats = [dict(start=i*24,end=(i+1)*24) for i in range(36)]
        self.assertEqual(len(partition(beats)),3)

    def test_cli_review_and_assembly(self):
        script = self.folder/"voice.txt"
        script.write_text("The lever rotates.",encoding="utf-8")
        def execute(*options):
            args = parser().parse_args(list(options))
            process(args,self.folder)
        resume = ["--resume","example","--max-usd","20","--approve-spend","--allow-reference-upload"]
        clip = self.folder/"synthetic.mp4"
        run(FFMPEG,"-v","error","-f","lavfi","-i","color=navy:s=720x1280:r=24",
            "-f","lavfi","-i","sine=frequency=220:sample_rate=48000","-t",3,
            "-c:v","libx264","-preset","ultrafast","-c:a","aac",clip)
        self.client.interactions.create.return_value = SimpleNamespace(
            id="local",status="completed",usage=None,
            output_video=SimpleNamespace(data=base64.b64encode(clip.read_bytes()).decode()))
        with patch("omni.create_client",return_value=self.client):
            execute("--run-id","example","--script",str(script),"--duration","3","--dry-run")
            self.client.interactions.create.assert_not_called()
            with self.assertRaisesRegex(ValueError,"Quality gate"):
                execute(*resume,"--draft")
            verify_fixture(self.folder,self.args)
            execute(*resume,"--draft")
            execute(*resume,"--review","APPROVE shot_001")
            execute(*resume,"--review","EDIT shot_001 lighten the scene")
            with self.assertRaisesRegex(ValueError,"correction"):
                execute(*resume,"--review","REGEN shot_001")
            self.assertFalse(read_json(self.folder/"state.json")["shot_001"]["approved"])
            execute(*resume,"--review","APPROVE shot_001")
            execute(*resume,"--final","--fresh-render")
            execute(*resume,"--approve-final","shot_001")
            execute(*resume,"--assemble","--sfx-mix",str(clip))
            info = probe(self.folder/"final_short.mp4")
            self.assertEqual(info["fps"],"24")
            self.assertTrue(info["audio"])
            plan = read_json(self.folder/"plan.json")
            plan["takes"][0]["prompt"] += " Updated."
            write_json(self.folder/"plan.json",plan)
            with self.assertRaisesRegex(ValueError,"approval"):
                execute(*resume,"--assemble")
