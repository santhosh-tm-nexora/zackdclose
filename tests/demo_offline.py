"""Generate a synthetic cut test. Output is explicitly marked as a fixture."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from config import ROOT, FFMPEG
from zackdclose.finish import assemble
from zackdclose.media import run
from zackdclose.planning import read_json
from pipeline import parser, process

for name in ("original-fixture","reference-fixture"):
    folder = ROOT/"runs"/name
    folder.mkdir(parents=True,exist_ok=True)
    options = ["--run-id",name,"--plan-only"]
    if name.startswith("reference"):
        source = folder/"source.mp4"
        run(FFMPEG,"-v","error","-y","-f","lavfi","-i",
            "color=black:s=180x320:r=30:d=36.2,drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:"
            "enable='between(t,1,1.95)+between(t,5,6.95)+between(t,12,20.95)+between(t,27,29.95)'",
            "-an",source)
        options += ["--ref-video",str(source),"--motion"]
    else:
        options += ["--topic","why a siphon works"]
    args = parser().parse_args(options)
    if not (folder/"plan.json").exists():
        process(args,folder)
    plan = read_json(folder/"plan.json")
    clips = []
    for take in plan["takes"]:
        path = folder/("synthetic_"+take["id"]+".mp4")
        run(FFMPEG,"-v","error","-y","-f","lavfi","-i","color=navy:s=720x1280:r=24",
            "-f","lavfi","-i","sine=frequency=300:sample_rate=48000",
            "-vf","drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='OFFLINE TEST  "+
            take["id"]+"':fontsize=32:fontcolor=white:x=(w-tw)/2:y=h/2",
            "-t",take["seconds"],"-c:v","libx264","-preset","ultrafast","-c:a","aac",path)
        clips.append(path)
    assemble(folder,plan,clips,args)
