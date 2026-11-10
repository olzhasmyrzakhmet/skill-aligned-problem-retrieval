"""Wait for OCR, pull it, run the embedding kernel, pull it, build neighbours. Stops at the first failure."""
import subprocess
import sys
import time

CMD = [sys.executable, "-m", "bank.kjob_bank"]


def run(*a: str) -> str:
    r = subprocess.run(CMD + list(a), capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("$", *a, "->", r.returncode, r.stdout[-400:], r.stderr[-300:], flush=True)
    if r.returncode:
        raise SystemExit(f"failed: {a}")
    return r.stdout.lower()


def wait(job: str, limit_h: float = 8.0) -> None:
    t = time.time()
    while time.time() - t < limit_h * 3600:
        s = run("status", job)
        if "complete" in s:
            return
        if "error" in s or "cancel" in s:
            raise SystemExit(f"{job} ended badly: {s[-200:]}")
        time.sleep(300)
    raise SystemExit(f"{job} timed out")


def main() -> None:
    wait("bankocr")
    run("pull", "bankocr")
    run("push", "bankemb")
    wait("bankemb")
    run("pull", "bankemb")
    r = subprocess.run([sys.executable, "-m", "bank.neighbours"], text=True)
    raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
