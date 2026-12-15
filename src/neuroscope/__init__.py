import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import psutil
import torch as t
from PIL import Image
from torch import nn

t.set_num_threads(3)


def save(img, name="view.png"):
    Image.fromarray((np.clip(img, 0, 1) * 255).astype("uint8")).save(name)


def timing(fn):
    with t.no_grad():
        fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        start = time.perf_counter()
        for i in range(10):
            fn()
        if t.cuda.is_available():
            t.cuda.synchronize()
        return round((time.perf_counter() - start) * 100, 4)


def devices():
    return ["cpu"] + (["cuda"] if t.cuda.is_available() else [])


history = []


def record(value):
    history.append(float(value))


def run(**params) -> dict:
    history.clear()
    t.manual_seed(44)
    np.random.seed(44)
    if t.cuda.is_available():
        t.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    data = experiment(**params)
    mem = psutil.Process().memory_info()
    data.update(
        seconds=round(time.perf_counter() - start, 3),
        peak_RAM_MiB=round(getattr(mem, "peak_wset", mem.rss) / 2**20, 2),
        GPU=t.cuda.get_device_name() if t.cuda.is_available() else "CPU",
        peak_allocated_MiB=round(t.cuda.max_memory_allocated() / 2**20, 2),
        curve=history.copy(),
    )
    Path("report.json").write_text(json.dumps(data, indent=2, default=float))
    return data


busy = threading.Lock()
error = ""


def launch(port: int = 8765):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/":
                self.reply(
                    Path(__file__).with_name("index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif p == "/state":
                self.reply(
                    json.dumps(
                        dict(
                            busy=busy.locked(),
                            error=error,
                            curve=history,
                            config=defaults,
                        )
                    ).encode()
                )
            elif p[1:] in ["report.json", "view.png"] and Path(p[1:]).is_file():
                self.reply(
                    Path(p[1:]).read_bytes(),
                    "image/png" if p.endswith("png") else "application/json",
                )
            else:
                self.send_error(404)

        def do_POST(self):
            if (
                self.headers.get("Origin") != f"http://127.0.0.1:{port}"
                or self.path != "/run"
                or not busy.acquire(False)
            ):
                return self.send_error(403)

            def job(raw):
                global error
                try:
                    error = ""
                    params = json.loads(raw)
                    assert set(params) == set(defaults)
                    run(**params)
                except Exception as e:
                    error = str(e)
                finally:
                    busy.release()

            threading.Thread(
                target=job,
                args=(self.rfile.read(min(2048, int(self.headers["Content-Length"]))),),
                daemon=True,
            ).start()
            self.reply(b"{}")

    print(f"http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["gui", "benchmark", *actions])
    parser.add_argument("--config", default="{}", help="JSON keyword arguments")
    a = parser.parse_args()
    print(dict(gui=launch, benchmark=run, **actions)[a.command](**json.loads(a.config)))


def inspect():
    return json.loads(Path("report.json").read_text())


defaults = dict(steps=150, expansion=3, penalty=0.01)
pairs = "France Paris Italy Rome Japan Tokyo Spain Madrid Turkey Ankara Germany Berlin China Beijing Greece Athens Egypt Cairo Canada Ottawa".split()
words = (
    "today yesterday now again here there recall fact the capital of is".split() + pairs
)


def corpus():
    prompts = [
        [w, "the", "capital", "of", country, "is", city]
        for w in words[:8]
        for country, city in zip(pairs[::2], pairs[1::2])
    ]
    return t.tensor([[words.index(w) for w in p] for p in prompts])


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(words), 32)
        self.pos = nn.Parameter(t.randn(6, 32) * 0.1)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    32, 4, 64, 0, batch_first=True, norm_first=True
                )
                for _ in range(3)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, len(words)))

    def forward(self, x):
        h = self.emb(x) + self.pos[: x.size(1)]
        mask = t.ones(x.size(1), x.size(1), device=x.device, dtype=t.bool).triu(1)
        for layer in self.layers:
            h = layer(h, src_mask=mask)
        return self.head(h)


@t.no_grad()
def trace(model, x, index=-1, replacement=None, position=-1):
    cache = {}

    def hook(i):
        def apply(module, args, y):
            if i == index:
                y = y.clone()
                y[:, position] = replacement
            cache[i] = y.detach().clone()
            return y

        return apply

    handles = [
        block.register_forward_hook(hook(i)) for i, block in enumerate(model.layers)
    ]
    try:
        return model(x)[:, -1], cache
    finally:
        for h in handles:
            h.remove()


def fit(model, loss, steps):
    opt = t.optim.AdamW(model.parameters(), lr=0.006)
    for i in range(steps):
        opt.zero_grad()
        v = loss()
        v.backward()
        opt.step()
        record(v.item())


def experiment(steps=150, expansion=3, penalty=0.01):
    assert 1 <= steps <= 800 and 1 <= expansion <= 12
    data = corpus()
    x, y = data[:, :-1], data[:, -1]
    model = LM()
    fit(
        model,
        lambda: nn.functional.cross_entropy(model(x).transpose(1, 2), data[:, 1:]),
        steps,
    )
    t.save(model.state_dict(), "lm.pt")
    model.load_state_dict(t.load("lm.pt", weights_only=True))
    clean, h = trace(model, x)
    bad = x.roll(1, 0)
    corrupt, _ = trace(model, bad)

    def gap(z):
        return float((z[t.arange(len(y)), y] - z[t.arange(len(y)), y.roll(1)]).mean())

    rows = []
    lens = []
    for i, v in h.items():
        a = v[:, -1]
        prob = model.head(a).detach().softmax(-1)[t.arange(len(y)), y]
        lens.append(prob.numpy())
        patched = gap(trace(model, bad, i, a)[0])

        def effect(r):
            return gap(trace(model, x, i, r)[0]) - gap(clean)

        diff = gap(clean) - gap(corrupt)
        rows.append(
            dict(
                layer=i,
                lens=prob.mean().item(),
                patched=patched,
                recovery=(patched - gap(corrupt)) / diff if diff else None,
                zero=effect(0),
                mean=effect(a.mean(0)),
                random=effect(t.randn_like(a) * a.std()),
            )
        )
    assert t.equal(clean, trace(model, x)[0])
    heat = np.array(lens)
    save(
        np.stack(
            [0.25 + 0.08 * heat, 0.12 + 0.78 * heat, 0.47 + 0.35 * heat], 2
        ).repeat(9, 0)
    )
    history.clear()
    a = h[1].flatten(0, 1)
    train = a[:360]
    z = (a - train.mean(0)) / train.std(0).clamp_min(0.001)
    sae = nn.Sequential(
        nn.Linear(32, 32 * expansion), nn.ReLU(), nn.Linear(32 * expansion, 32)
    )
    fit(
        sae,
        lambda: (
            (sae(z[:360]) - z[:360]).square().mean() + penalty * sae[:2](z[:360]).mean()
        ),
        steps,
    )
    t.save(sae.state_dict(), "sae.pt")
    test = z[360:]
    f = sae[:2](test).detach()
    e = test - sae(test).detach()
    times = {}
    for d in devices():
        model.to(d)
        inputs = x.to(d)
        times[d] = timing(lambda: trace(model, inputs))
    return dict(
        rows=rows,
        accuracy=float((clean.argmax(1) == y).float().mean()),
        gap=gap(clean),
        corrupt=gap(corrupt),
        heldout_mse=e.square().mean().item(),
        explained=float(1 - e.var() / test.var()),
        active=float((f > 0).sum(1).float().mean()),
        dead=float((f.amax(0) == 0).float().mean()),
        frequency=(f > 0).float().mean(0).tolist(),
        examples=[words[j] for j in x[60:].flatten()[f.argmax(0)[:10]]],
        ms=times,
    )


def analyze(prompt="today the capital of France is"):
    model = LM()
    model.load_state_dict(t.load("lm.pt", weights_only=True))
    x = t.tensor([[words.index(w) for w in prompt.split()]])
    _, h = trace(model, x)
    return [words[model.head(v)[0, -1].argmax()] for v in h.values()]


def check():
    m = LM()
    x = corpus()[:2, :6]
    base, h = trace(m, x)
    assert not t.equal(base, trace(m, x, 2, 0)[0])
    assert t.equal(base, trace(m, x)[0]) and not any(
        block._forward_hooks for block in m.layers
    )
    assert t.allclose(h[0][0, :3], h[0][1, :3], atol=1e-5)


actions = {
    "inspect": inspect,
    "collect": run,
    "lens": analyze,
    "patch": run,
    "ablate": run,
    "train-sae": run,
    "features": inspect,
    "evaluate": inspect,
}
