"""Create five near-equilibrium water geometries at fixed O–H distance."""

import csv
from math import cos, radians, sin
from pathlib import Path


def main():
    root = Path("data/water")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "molecules.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "xyz", "charge", "spin", "mode", "output"])
        for angle in (102.5, 103.5, 104.5, 105.5, 106.5):
            half = radians(angle / 2)
            y, z = 0.958 * sin(half), 0.958 * cos(half)
            name = "water" if angle == 104.5 else f"water_{angle:g}"
            split = "validation" if angle == 104.5 else "train"
            xyz = root / f"{name}.xyz"
            xyz.write_text(
                f"3\nWater, H-O-H angle {angle} degrees, coordinates in angstrom\n"
                f"O 0 0 0\nH 0 {y:.10f} {z:.10f}\nH 0 {-y:.10f} {z:.10f}\n"
            )
            writer.writerow([name, xyz.name, 0, 0, "rks", f"{split}/{name}.npz"])


if __name__ == "__main__":
    main()
