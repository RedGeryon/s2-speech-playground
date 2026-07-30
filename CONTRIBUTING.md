# Contributing

Please keep changes scoped to the standalone local playground. Do not add model
weights, generated audio, local benchmark JSON, personal reference clips,
credentials, or vendored upstream repositories to commits.

Before opening a pull request, run:

```bash
bash -n scripts/*.sh
python3 -m py_compile server.py mlx_speech_server.py benchmarks/*.py
node --check static/app.js
git diff --check
```

For benchmark changes, state the model revision, platform profile, cold versus
warm measurement, prompt/seed, and whether optimizations were enabled.
## Apple runtime updates

The Apple Silicon runtime is intentionally pinned in `requirements-mlx.lock`.
When updating it, edit `requirements-mlx.in`, regenerate the lock with
`uv pip compile --universal requirements-mlx.in -o requirements-mlx.lock`, and
test a real generation and benchmark on Apple Silicon before proposing the
change.
