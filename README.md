# denserewardmodel.com

Static site for the blog post "Dense Robot Reward Models: a short survey" (10 models, spotlight on RoboProgress).

- `index.html`, `css/style.css`: the page (no build step, no external dependencies).
- `img/`: figures. `02`-`04` are drawn by `tools/make_figures.py`; the others come from the RoboProgress project page.
- `media/`: method and failure-synthesis animations from the RoboProgress project page.
- `CNAME`: custom domain.

Preview locally:

```bash
python3 -m http.server 8792
```

Regenerate the charts:

```bash
uv run --with matplotlib python tools/make_figures.py
```
