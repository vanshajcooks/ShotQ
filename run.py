"""
run.py - Convenience Launcher for ShotIQ Streamlit Application

Usage:
    python run.py
Or directly:
    streamlit run app/Home.py
"""

import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
HOME_APP = PROJECT_ROOT / "app" / "Home.py"


def main():
    print("=" * 60)
    print("LAUNCHING SHOTIQ FOOTBALL ANALYTICS APPLICATION")
    print("=" * 60)
    print(f"Target file: {HOME_APP}")
    print("Running Streamlit server...")
    
    # Use current python executable to invoke streamlit module
    cmd = [sys.executable, "-m", "streamlit", "run", str(HOME_APP), "--server.headless", "true"]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n[INFO] ShotIQ application stopped.")


if __name__ == "__main__":
    main()
