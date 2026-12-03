# dynamo-bench

Weekly benchmarks of **where TorchDynamo's compile time goes** (bytecode tracing, guard building,
guard evaluation, restarts, AOTAutograd, …) on 22 HuggingFace models, run against each Saturday's
PyTorch nightly on CPU.

**Dashboard: https://guilhermeleobas.github.io/dynamo-bench/**

## Usage

Everything runs through [pixi](https://pixi.sh):

```bash
pixi run -e hf bench        # run the models against the pinned nightly; writes runs/<date>_<commit>/
pixi run -e site serve      # rebuild site/data.js and serve the dashboard at http://localhost:8000
```

Results in `runs/` are deployed to GitHub Pages by `.github/workflows/pages.yml` on every push to `main`.
