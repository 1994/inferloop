"""Repack a component-directory Omni package as one checkpoint without changing any weight byte.

usage: merge-omni-package.py PACKAGE TEMPLATE_CONFIG_JSON OUTPUT
"""
import json, shutil, struct, sys
from pathlib import Path

package, template, output = map(Path, sys.argv[1:])
output.mkdir(parents=True)
weight_map, total = {}, 0
for part in ("thinker", "talker", "code2wav"):
    for source in sorted((package / part).glob("*.safetensors")):
        target = output / f"{part}-{source.name}"
        with source.open("rb") as src, target.open("wb") as dst:
            header = json.loads(src.read(struct.unpack("<Q", src.read(8))[0]))
            renamed = {k if k == "__metadata__" else f"{part}.{k}": v for k, v in header.items()}
            raw = json.dumps(renamed, separators=(",", ":")).encode()
            raw += b" " * (-len(raw) % 8)
            dst.write(struct.pack("<Q", len(raw)) + raw)
            shutil.copyfileobj(src, dst, 16 << 20)
        weight_map |= {k: target.name for k in renamed if k != "__metadata__"}
        total += source.stat().st_size
config = json.loads(template.read_text())
config.pop("quantization_config", None)
for part in ("thinker", "talker", "code2wav"):
    own = json.loads((package / part / "config.json").read_text())
    config[f"{part}_config"] = config[f"{part}_config"] | {k: v for k, v in own.items() if k != "quantization_config"}
quant = json.loads((package / "thinker/config.json").read_text())["quantization_config"]
config["thinker_config"]["quantization_config"] = quant
(output / "config.json").write_text(json.dumps(config, indent=2))
(output / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}))
for path in package.iterdir():
    if path.is_file() and path.name not in ("README.md", ".gitattributes") and not path.name.endswith(".log"):
        shutil.copy2(path, output / path.name)
shutil.copy2(template.parent / "generation_config.json", output / "generation_config.json")
print(len(weight_map), "tensors", total / 1e9, "GB")
