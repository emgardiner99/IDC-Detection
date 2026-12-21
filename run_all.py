"""Run the whole pipeline in order. Add --quick for a test (2 epochs per network)."""
import subprocess
import sys
import time

quick = ["--quick"] if "--quick" in sys.argv else []
extra = ["--no-pretrained"] if "--no-pretrained" in sys.argv else []
steps = [
    ["src.prepare"],
    ["src.eda"],
    ["src.baseline"],
    ["src.train_cnn", *quick],
    ["src.train_resnet", *quick, *extra],
    ["src.evaluate", *extra],
]
t0 = time.time()
for step in steps:
    print(f"\n=== python -m {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, "-m", *step], check=True)
print(f"\nAll steps finished in {(time.time() - t0) / 60:.1f} min")
