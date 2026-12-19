"""Wait for the atomic winner seal before starting an independent replication."""
import sys, os, time, subprocess, json, pathlib
root=pathlib.Path(__file__).resolve().parent
os.chdir(root)
choice=root/'protocol/winner.json'
stop=time.monotonic()+10*3600
print(time.strftime('%H:%M:%S'), 'waiting for complete screening',flush=True)
while not choice.is_file():
    if time.monotonic()>stop:
        raise TimeoutError("No sealed choice within 10h. Inspect logs/screen.log before resuming.")
    time.sleep(15)
winner=json.loads(choice.read_text())['selected']
if winner is not None and not (root/'replicate/conclusion.json').exists():
    print(time.strftime('%H:%M:%S'),winner['rule'],winner['tier'],flush=True)
    subprocess.run([sys.executable,'-u','-B','confirm.py','run'],check=True)
print(time.strftime('%H:%M:%S'), 'done',flush=True)
