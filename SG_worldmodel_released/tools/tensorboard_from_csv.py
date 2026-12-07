"""Mirror completed training epochs from train.csv into TensorBoard."""

import argparse
import csv
from pathlib import Path
import time

from torch.utils.tensorboard import SummaryWriter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing train.csv")
    args = parser.parse_args()
    source = args.run / "train.csv"
    if not source.is_file():
        parser.error(f"Training CSV not found: {source}")

    writer = SummaryWriter(str(args.run / "tensorboard"))
    epoch = 0
    try:
        while True:
            # The trainer can be writing a row while this process reads the CSV.
            contents = source.read_text()
            complete = contents[:contents.rfind("\n") + 1]
            for row in csv.DictReader(complete.splitlines()):
                step = int(row["epoch"])
                if step <= epoch:
                    continue
                for name, value in row.items():
                    if name != "epoch":
                        writer.add_scalar(f"train/{name}", float(value), step)
                epoch = step
            writer.flush()
            time.sleep(5)
    except KeyboardInterrupt:
        pass
    finally:
        writer.close()


if __name__ == "__main__":
    main()
