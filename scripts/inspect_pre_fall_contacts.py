import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Inspect contact loads preceding a fall.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--fall-time", type=float, required=True)
    parser.add_argument("--window", type=float, default=1.0)
    args = parser.parse_args()

    with np.load(args.input / "trajectory.npz", allow_pickle=False) as data:
        names = data["contact_body_names"][0]
        time = data["time"]

        mask = (time >= args.fall_time - args.window) & (time < args.fall_time)
        indices = np.flatnonzero(mask)

        if not len(indices):
            raise ValueError("No samples found in the selected time window.")

        print("\n--- PRE-FALL CONTACT ANALYSIS ---")

        for i, name in enumerate(names):
            forces = data["contact_normal_force"][indices, i]
            idx = indices[np.argmax(forces)]

            print(f"\nBody: {name}")
            print(f"Peak normal load: {data['contact_normal_force'][idx, i]:.2f} N")
            print(f"Time: {time[idx]:.4f} s")
            print(f"World force: {data['contact_force_w'][idx, i]}")
            print(f"Base tilt: {data['base_tilt'][idx]:.2f} deg")


if __name__ == "__main__":
    main()
