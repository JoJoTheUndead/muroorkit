import json, subprocess, sys
def run(*args):
    out=subprocess.run([sys.executable,"-m","muroorkit.cli",*args],
                       capture_output=True,text=True,cwd=".")
    assert out.returncode==0, out.stderr
    return json.loads(out.stdout)
def test_cli_uturn(): assert run("uturn","--main","2400","--left","400")["recommended"]=="median_uturn"
def test_cli_mosque(): assert run("mosque","--capacity","1000","--spaces","100")["shortfall"]>0
def test_cli_signal(): assert run("signal","--green","40","--volume","500")["los"] in "ABCDEF"
def test_cli_roundabout(): assert run("roundabout","--entry","400","--circulating","600")["capacity"]>0
def test_cli_warrant(): assert run("warrant","--major","800","--minor","300")["warrant_met"] is True
def test_cli_incident(): assert run("incident","--demand","2000","--capacity","1000")["max_queue_veh"]==1000
def test_cli_gate_sim(): assert len(run("gate-sim","--vehicles","1200"))==6
