# NeuroScope

Residual stream observatory · Local research preview

![Application Screenshot](docs/images/screenshot.png)

## Windows quick start
From the project directory in a Python 3.12 environment

```powershell
python -m pip install .
neuroscope benchmark
neuroscope gui
```

Open http://127.0.0.1:8765. Use a dedicated working directory. Runs replace demo outputs there. Input fields accept JSON values.

## SDK and commands

`import neuroscope as lab` then `lab.run(**lab.defaults)`. Each command accepts keyword arguments via `--config` as a JSON object. Run benchmark first.

- `neuroscope inspect` calls `lab.inspect()`
- `neuroscope collect` calls `lab.run(**params) -> dict`
- `neuroscope lens` calls `lab.analyze(prompt='today the capital of France is')`
- `neuroscope patch` calls `lab.run(**params) -> dict`
- `neuroscope ablate` calls `lab.run(**params) -> dict`
- `neuroscope train-sae` calls `lab.run(**params) -> dict`
- `neuroscope features` calls `lab.inspect()`
- `neuroscope evaluate` calls `lab.inspect()`

## Experiment and limitations
A local three-block causal Transformer learns a small constructed capital prediction corpus from scratch. Clean and shifted-country pairs share a prefix. Accuracy measures memorization. Each intervention replaces the final residual position. Recovery is the mean clean-vs-shifted logit gap restored relative to corrupted input. Held-out refers to SAE prompts only. No pretrained Hugging Face adapter or head attribution.

## Install the preview wheel

    python -m pip install https://raw.githubusercontent.com/waybe123/NeuroScope/main/dist/waybe_neuroscope-0.1.0-py3-none-any.whl

## Verification

The included report.json records a local Windows run. Time includes setup and output writing. GPU memory measures peak PyTorch allocations. Training uses CPU. Device comparisons cover inference where available. For core tests install pytest and run python -m pytest tests. For the separate Windows UI test install playwright and Edge, then run python -m pytest smoke_test.py with the package installed and port 8765 free. The GUI runs the bundled experiment and exports its JSON. Detailed workflows use the SDK.

