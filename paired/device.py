"""Export a one-crop ONNX graph and check its scores against the batch reader."""

from pathlib import Path
import sys
import csv
import onnx
import numpy as np
from PIL import Image
import onnxruntime as rt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reader import features


def run(root, output):
    output.mkdir(exist_ok=True, parents=True)
    opt = rt.SessionOptions()
    opt.intra_op_num_threads = 1

    def load(p):
        return rt.InferenceSession(str(p), opt, providers=["CPUExecutionProvider"])

    weights = HERE / "balanced.onnx"
    m = onnx.load(weights)
    target = output / "one-crop.onnx"
    for port in [m.graph.input[0], m.graph.output[0]]:
        port.type.tensor_type.shape.dim[0].dim_value = 1
    onnx.checker.check_model(m)
    onnx.save(m, target)
    a = load(weights)
    b = load(target)
    with (root / "views.csv").open() as f:
        rows = list(csv.DictReader(f))
    for split in ["valid", "test"]:
        x = []
        for r in rows:
            if r["split"] != split:
                continue
            with Image.open(root / r["image"]) as image:
                x.extend(
                    features(image.crop((t, 0, t + 128, 128)))[0] for t in (0, 128)
                )
        x = np.stack(x)
        assert x.shape == (864 if split == "valid" else 1152, 151)
        # Compare exactly the prediction used for each crop, retaining float tolerance.
        y = a.run(None, {"features": x})[0]
        p = np.concatenate([b.run(None, {"features": r[None, :]})[0] for r in x])
        np.testing.assert_allclose(p, y, rtol=0.00005, atol=0.00001)
        assert (p.argmax(1) == y.argmax(1)).all()
        assert ((p.max(1) >= 0.94) == (y.max(1) >= 0.94)).all()
        print(split, x.shape, "max difference", np.abs(p - y).max())
        if split == "valid":
            np.save(output / "validation-features.npy", x, allow_pickle=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
