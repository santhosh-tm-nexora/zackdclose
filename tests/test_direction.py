from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from config import FFMPEG
from omni import Session
from pipeline import parser, process
from zackdclose.direction import CHECKS, FIELDS, LOCKS, direct, gate
from zackdclose.media import run
from zackdclose.planning import read_json, write_json


def verify_fixture(folder, args):
    plan = read_json(folder/"plan.json")
    session = Session(folder,args)
    ids = [t["id"] for t in plan["takes"]]
    def respond(stage,prompt,sheets,file):
        notes = "The yellow lever turns clockwise under soft overhead light."
        if stage=="analysis":
            result = dict(locks=dict.fromkeys(LOCKS,notes),observations=dict.fromkeys(ids,notes))
        elif stage=="direction":
            result = {"takes":{t["id"]:dict(**dict.fromkeys(FIELDS,notes),
                      beat_actions=[notes]*len(t["beats"].splitlines())) for t in plan["takes"]}}
        else:
            result = {"pass":True,"issues":[],"approved_ids":ids,"checks":dict.fromkeys(CHECKS,notes)}
        write_json(file,result)
    with patch.object(session,"call",side_effect=respond) as calls:
        direct(plan,session)
        assert [c.args[0] for c in calls.call_args_list]==["analysis","direction","verification"]
    write_json(folder/"plan.json",plan)
    gate(plan,folder)
    return plan


class PlanningTests(TestCase):
    def test_reference(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder/"sample.mp4"
            run(FFMPEG,"-v","error","-f","lavfi","-i","color=red:s=180x320:d=4",video)
            cuts = folder/"cuts.json"
            write_json(cuts,[0,1,4])
            args = parser().parse_args(["--run-id","demo","--ref-video",str(video),
                                        "--cuts",str(cuts),"--plan-only"])
            process(args,folder)
            plan = verify_fixture(folder,args)
            self.assertIn("1.000-4.000s",plan["takes"][0]["prompt"])
            plan["takes"][0]["prompt"]="Follow source beat 2"
            with self.assertRaisesRegex(ValueError,"invalidated"):
                gate(plan,folder)

    def test_reserve_across_resumes(self):
        with TemporaryDirectory() as tmp, patch("omni.FX",Decimal("92")),patch("omni.FX_DATE","2026-12-18"):
            folder = Path(tmp)
            write_json(folder/"cost_log.json",[dict(stage="analysis",key="prior",status="done",
                      fx="92",reserve_usd="0.21")])
            args = parser().parse_args(["--resume","demo","--approve-planning","--max-usd","10"])
            client = Mock()
            with self.assertRaisesRegex(ValueError,"INR 20"):
                Session(folder,args,client).call("direction","prompt",[],folder/"response.json")
            client.interactions.create.assert_not_called()
