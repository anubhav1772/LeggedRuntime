import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Inspect peak contact force for a selected body.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--body", type=str, required=True)
    args = parser.parse_args()

    with np.load(args.input / "trajectory.npz", allow_pickle=False) as data:
        names = list(data["contact_body_names"][0])

        if args.body not in names:
            raise ValueError(f"Unknown contact body: {args.body}. Available bodies: {names}")

        body_idx = names.index(args.body)

        forces = data["contact_normal_force"][:, body_idx]
        idx = np.argmax(forces)

        print("\n--- PEAK CONTACT FORCE ---")
        print(f"Body:             {args.body}")
        print(f"Sample index:     {idx}")
        print(f"Simulation time:  {data['time'][idx]:.4f} s")
        print(f"Normal force:     {forces[idx]:.4f} N")
        print(f"World force:      {data['contact_force_w'][idx, body_idx]} N")
        print(f"Contact count:    {data['contact_count'][idx, body_idx]}")
        print(f"Base tilt:        {data['base_tilt'][idx]:.4f} deg")
        print(f"Action norm:      {np.linalg.norm(data['action'][idx]):.4f}")


if __name__ == "__main__":
    main()
