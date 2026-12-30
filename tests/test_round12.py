import subprocess, sys, os
from muroorkit import report, uturn, mosque
def test_html_report(tmp_path):
    path=str(tmp_path/"r.html")
    report.write_report(path,"Test <script>",[("U-turn",uturn.compare(2400,400))])
    text=open(path,encoding="utf-8").read()
    assert "<script>" not in text.replace("&lt;script&gt;","")
    assert "median_uturn" in text
def test_chart(tmp_path):
    path=str(tmp_path/"c.png")
    report.sensitivity_chart(path,[800,1600,2400],400)
    assert os.path.getsize(path)>1000
def test_cli_arabic_and_new():
    out=subprocess.run([sys.executable,"-m","muroorkit.cli","--ar","park-ride",
                        "--riders","10000"],capture_output=True,text=True)
    assert out.returncode==0 and "نتائج" in out.stdout
    out=subprocess.run([sys.executable,"-m","muroorkit.cli","event",
                        "--attendance","20000"],capture_output=True,text=True)
    assert out.returncode==0 and "cars" in out.stdout
