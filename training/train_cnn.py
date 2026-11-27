"""Entraîne le petit CNN de reconnaissance des caractères MRZ et l'exporte en ONNX.

Les données sont des glyphes SYNTHÉTIQUES produits par le programme C++ (même rendu, mêmes
déformations et même normalisation que dans la chaîne de lecture) :

    ./build/cardsense glyphes training/train.bin --graine 1 --par-classe 400
    ./build/cardsense glyphes training/val.bin   --graine 2 --par-classe 100
    python3 training/train_cnn.py training/train.bin training/val.bin assets/models/mrz_glyphes_cnn.onnx

Le modèle est entraîné avec JAX + Optax, puis le graphe ONNX (opset 11) est écrit à la main avec
`onnx.helper` : Conv -> Relu -> MaxPool (x3) -> Flatten -> Gemm -> Relu -> Gemm.
Le C++ l'exécute avec cv::dnn (OpenCV 4.6).
"""

import json
import struct
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import onnx
import optax
from onnx import TensorProto, helper, numpy_helper

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"
SEED = 2027


def load(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"CSGL", "format de fichier inattendu"
        n, h, w = struct.unpack("<III", f.read(12))
        images = np.frombuffer(f.read(n * h * w), dtype=np.uint8).reshape(n, 1, h, w)
        labels = np.frombuffer(f.read(n), dtype=np.uint8).astype(np.int32)
    return images.astype(np.float32) / 255.0, labels


def conv(x, w, b):
    y = jax.lax.conv_general_dilated(x, w, (1, 1), ((1, 1), (1, 1)), dimension_numbers=("NCHW", "OIHW", "NCHW"))
    return y + b[None, :, None, None]


def maxpool(x):
    # MaxPool 2x2, pas de 2, sans remplissage (arrondi inférieur, comme ONNX par défaut).
    return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 1, 2, 2), (1, 1, 2, 2), "VALID")


def forward(params, x):
    for i in range(3):
        x = maxpool(jax.nn.relu(conv(x, params[f"c{i}w"], params[f"c{i}b"])))
    x = x.reshape(x.shape[0], -1)
    x = jax.nn.relu(x @ params["d0w"] + params["d0b"])
    return x @ params["d1w"] + params["d1b"]


def init(key, h, w):
    shapes = {"c0w": (16, 1, 3, 3), "c1w": (32, 16, 3, 3), "c2w": (64, 32, 3, 3)}
    params = {}
    keys = jax.random.split(key, 5)
    for i, (name, shape) in enumerate(shapes.items()):
        fan_in = shape[1] * 9
        params[name] = jax.random.normal(keys[i], shape) * np.sqrt(2.0 / fan_in)
        params[name.replace("w", "b")] = jnp.zeros(shape[0])
    flat = 64 * (h // 8) * (w // 8)
    params["d0w"] = jax.random.normal(keys[3], (flat, 128)) * np.sqrt(2.0 / flat)
    params["d0b"] = jnp.zeros(128)
    params["d1w"] = jax.random.normal(keys[4], (128, len(ALPHABET))) * np.sqrt(1.0 / 128)
    params["d1b"] = jnp.zeros(len(ALPHABET))
    return params


def export_onnx(params, h, w, path):
    p = {k: np.asarray(v, dtype=np.float32) for k, v in params.items()}
    nodes, inits = [], []
    x = "glyphes"
    for i in range(3):
        inits += [numpy_helper.from_array(p[f"c{i}w"], f"c{i}w"), numpy_helper.from_array(p[f"c{i}b"], f"c{i}b")]
        nodes.append(helper.make_node("Conv", [x, f"c{i}w", f"c{i}b"], [f"conv{i}"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [f"conv{i}"], [f"relu{i}"]))
        nodes.append(helper.make_node("MaxPool", [f"relu{i}"], [f"pool{i}"], kernel_shape=[2, 2], strides=[2, 2]))
        x = f"pool{i}"
    nodes.append(helper.make_node("Flatten", [x], ["flat"], axis=1))
    # Poids des couches denses stockés (sortie, entrée) avec transB=1 : c'est la forme qu'attend
    # l'importeur ONNX d'OpenCV 4.6 pour un Gemm avec biais.
    inits += [numpy_helper.from_array(np.ascontiguousarray(p["d0w"].T), "d0w"), numpy_helper.from_array(p["d0b"], "d0b"),
              numpy_helper.from_array(np.ascontiguousarray(p["d1w"].T), "d1w"), numpy_helper.from_array(p["d1b"], "d1b")]
    nodes.append(helper.make_node("Gemm", ["flat", "d0w", "d0b"], ["dense0"], transB=1))
    nodes.append(helper.make_node("Relu", ["dense0"], ["hidden"]))
    nodes.append(helper.make_node("Gemm", ["hidden", "d1w", "d1b"], ["logits"], transB=1))
    graph = helper.make_graph(
        nodes, "mrz_glyphes",
        [helper.make_tensor_value_info("glyphes", TensorProto.FLOAT, ["N", 1, h, w])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", len(ALPHABET)])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], producer_name="cardsense")
    model.doc_string = "CNN glyphes MRZ, classes : " + ALPHABET
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    x_train, y_train = load(sys.argv[1])
    x_val, y_val = load(sys.argv[2])
    _, _, h, w = x_train.shape
    print(f"entraînement : {len(x_train)} glyphes, validation : {len(x_val)}, taille {h}x{w}")

    params = init(jax.random.PRNGKey(SEED), h, w)
    optimizer = optax.adam(optax.cosine_decay_schedule(2e-3, decay_steps=18 * (len(x_train) // 128)))
    state = optimizer.init(params)

    @jax.jit
    def step(params, state, x, y):
        def loss_fn(p):
            logits = forward(p, x)
            return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()
        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    predict = jax.jit(lambda p, x: jnp.argmax(forward(p, x), axis=1))
    rng = np.random.default_rng(SEED)
    start = time.time()
    for epoch in range(18):
        order = rng.permutation(len(x_train))
        losses = []
        for i in range(0, len(order) - 127, 128):
            idx = order[i:i + 128]
            # Petite augmentation supplémentaire : décalage d'un pixel.
            xb = np.roll(x_train[idx], rng.integers(-1, 2), axis=3)
            params, state, loss = step(params, state, xb, y_train[idx])
            losses.append(float(loss))
        accuracy = float((np.asarray(predict(params, x_val)) == y_val).mean())
        print(f"époque {epoch + 1:2d}  perte {np.mean(losses):.4f}  précision validation {accuracy * 100:.2f} %")
    print(f"durée : {time.time() - start:.0f} s")

    predictions = np.asarray(predict(params, x_val))
    confusions = {}
    for truth, guess in zip(y_val, predictions):
        if truth != guess:
            key = f"{ALPHABET[truth]}->{ALPHABET[guess]}"
            confusions[key] = confusions.get(key, 0) + 1
    print("confusions les plus fréquentes :", sorted(confusions.items(), key=lambda kv: -kv[1])[:8])

    export_onnx(params, h, w, sys.argv[3])
    report = {"precision_validation": round(float((predictions == y_val).mean()), 4),
              "glyphes_entrainement": int(len(x_train)), "glyphes_validation": int(len(x_val)),
              "parametres": int(sum(np.asarray(v).size for v in params.values()))}
    with open(sys.argv[3].replace(".onnx", ".json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("modèle écrit :", sys.argv[3], report)


if __name__ == "__main__":
    main()
