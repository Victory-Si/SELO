"""Train and localize using user-provided NPZ inputs; no bundled data or weights."""

import argparse
import sys

import numpy as np

from selo_wiloc import Localizer, SourceScene
from selo_wiloc.train import train_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True,
                        help="Training scene NPZ: x, mask, xy, ap_ids; repeat for more scenes")
    parser.add_argument("--target", required=True,
                        help="NPZ: support_x, support_mask, support_xy, query_x, query_mask, ap_ids")
    parser.add_argument("--tau", type=float, required=True,
                        help="Source-selected threshold, fixed for training and inference")
    parser.add_argument("--steps", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    sources = [SourceScene.from_npz(path) for path in args.source]
    encoder = train_encoder(sources, tau=args.tau, steps=args.steps,
                            seed=args.seed, device=args.device)
    with np.load(args.target, allow_pickle=False) as data:
        localizer = Localizer(encoder, data["support_x"], data["support_mask"],
                              data["support_xy"], data["ap_ids"], tau=args.tau)
        prediction = localizer.predict(data["query_x"], data["query_mask"], data["ap_ids"])
    np.savetxt(sys.stdout, prediction, delimiter=",", header="x_m,y_m", comments="")


if __name__ == "__main__":
    main()
