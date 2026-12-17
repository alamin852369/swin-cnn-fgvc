"""Serve the SwinCNN simulator and, given a checkpoint, run the trained model on photos sent by the page.

Simulator only (no PyTorch needed):
    python simulation/server.py

With a trained model (adds predictions, the real patch-wise map and Grad-CAM to the page):
    python simulation/server.py --checkpoint runs/cub_swin_cnn/best_model.pth --data-root /path/to/data

Then open http://127.0.0.1:8765/ . --data-root is only read for class names (CUB_200_2011/classes.txt, ...);
for CUB-200-2011 it may also be a Hugging Face cache folder (see datasets/cub.py).
The server binds to 127.0.0.1 and serves only simulation/ and figures/.

API
    GET  /api/info      {"model": bool, "checkpoint", "epoch", "val_accuracy", "config", "class_names": bool}
    POST /api/predict   body {"image": data URL}; the page sends its 510 x 510 resized photo.
                        Returns, for the center 384 x 384 crop:
                          grid                 G, side of the feature grid (12 for Swin, 24 for ViT-B/16)
                          top5                 [{index, name, prob}] of the main head
                          feat_mean            G x G channel mean of the backbone features F
                          cam                  G x G Grad-CAM of the predicted class on F, scaled to [0, 1]
                        and with the patch-wise module:
                          cnn_top5             [{index, name, prob}] of the auxiliary CNN head
                          class_maps           five G x G maps of M_cnn, for the classes in cnn_top5
                          cnn_map              G x G A_cnn (tanh of the mean of the top-k maps)
                          align_mse            the alignment loss MSE(A_cnn, A_swin) for this photo
"""

import argparse
import base64
import io
import json
import posixpath
import sys
import threading
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MAX_BODY = 20 * 1024 * 1024
STATIC_PREFIXES = ("/simulation/", "/figures/")


def rounded(tensor, digits=4):
    """Nested lists with a fixed number of decimals, to keep the JSON small."""
    scale = 10 ** digits
    return (tensor.detach().float() * scale).round().div(scale).tolist()


def default_device(torch):
    """torch's current accelerator when one is available, otherwise the device of a new tensor."""
    backend = getattr(torch, "accelerator", None)
    if backend is not None and backend.is_available():
        return backend.current_accelerator()
    return torch.empty(0).device


class ModelService:
    """Loads a checkpoint once and answers /api/predict."""

    def __init__(self, checkpoint, data_root=None, device=None):
        import torch
        from datasets.common import build_transform
        from models import load_checkpoint

        self.torch = torch
        self.device = torch.device(device) if device else default_device(torch)
        self.model, self.config, ckpt = load_checkpoint(checkpoint, self.device)
        self.transform = build_transform(train=False)
        self.lock = threading.Lock()
        self.class_names = None
        if data_root:
            try:
                from datasets import build_dataset
                self.class_names = build_dataset(self.config["dataset"], data_root, train=False).class_names
            except Exception as e:  # class names are optional
                print(f"Could not read class names from {data_root}: {e}")
        self.info = {
            "model": True,
            "checkpoint": Path(checkpoint).name,
            "epoch": ckpt.get("epoch"),
            "val_accuracy": ckpt.get("val_accuracy"),
            "config": self.config,
            "class_names": self.class_names is not None,
        }
        print(f"Loaded {checkpoint}: {self.config}")

    def name(self, index):
        return self.class_names[index] if self.class_names else f"class {index + 1}"

    def top5(self, logits):
        probs = logits.softmax(-1)
        values, indices = probs.topk(min(5, probs.numel()))
        return [{"index": int(i), "name": self.name(int(i)), "prob": float(v)} for v, i in zip(values, indices)]

    def predict(self, image):
        torch, model = self.torch, self.model
        x = self.transform(image).unsqueeze(0).to(self.device)
        store = {}
        hooks = [model.swin_base_model.register_forward_hook(lambda m, i, o: store.__setitem__("feat", o))]
        if model.cnn_model is not None:
            hooks.append(model.cnn_model.register_forward_hook(lambda m, i, o: store.__setitem__("cnn", o)))
        with self.lock:
            try:
                prediction, cnn_logits, swin_map, cnn_map = model(x)
            finally:
                for h in hooks:
                    h.remove()
            feat = store["feat"]                                    # (1, C, G, G)
            predicted = int(prediction[0].argmax())
            grad, = torch.autograd.grad(prediction[0, predicted], feat)

        with torch.no_grad():
            cam = torch.relu((grad.mean(dim=(2, 3), keepdim=True) * feat).sum(dim=1))[0]
            cam = cam / (cam.max() + 1e-8)
            result = {
                "grid": int(feat.shape[-1]),
                "top5": self.top5(prediction[0]),
                "feat_mean": rounded(feat[0].mean(dim=0)),
                "cam": rounded(cam),
            }
            if cnn_logits is not None:
                cnn_top5 = self.top5(cnn_logits[0])
                result.update({
                    "cnn_top5": cnn_top5,
                    "class_maps": [rounded(store["cnn"][0, c["index"]]) for c in cnn_top5],
                    "cnn_map": rounded(cnn_map[0]),
                    "align_mse": float(torch.nn.functional.mse_loss(cnn_map, swin_map)),
                })
        return result


class Handler(SimpleHTTPRequestHandler):
    service = None  # ModelService, or None for the simulator only

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")   # lets index.html opened from disk connect
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def static_allowed(self):
        path = posixpath.normpath(unquote(urlparse(self.path).path))
        return any(path.startswith(p) for p in STATIC_PREFIXES)

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()

    def do_HEAD(self):
        if self.static_allowed():
            super().do_HEAD()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/simulation", "/simulation/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/simulation/index.html")
            self.end_headers()
        elif path == "/api/info":
            self.send_json(self.service.info if self.service else {"model": False})
        elif self.static_allowed():
            super().do_GET()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if self.service is None:
            self.send_json({"error": "No checkpoint loaded: start server.py with --checkpoint"}, HTTPStatus.SERVICE_UNAVAILABLE)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            self.send_json({"error": f"Request body must be 1 byte to {MAX_BODY} bytes"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return
        try:
            from PIL import Image

            payload = json.loads(self.rfile.read(length))
            data = payload["image"].split(",", 1)[-1]
            image = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        except Exception as e:
            self.send_json({"error": f"Could not read the image: {e}"}, HTTPStatus.BAD_REQUEST)
            return
        try:
            self.send_json(self.service.predict(image))
        except Exception as e:
            self.send_json({"error": f"Model error: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    p = argparse.ArgumentParser(description="Serve the SwinCNN simulator, optionally with a trained model")
    p.add_argument("--checkpoint", help="best_model.pth written by train.py; without it, simulation only")
    p.add_argument("--data-root", help="Dataset folder, only used to read class names")
    p.add_argument("--device", help="torch device string for the model (default: chosen by torch)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()

    Handler.service = ModelService(args.checkpoint, args.data_root, args.device) if args.checkpoint else None
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"SwinCNN simulator: http://{args.host}:{args.port}/  ({'trained model' if Handler.service else 'simulation only'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
