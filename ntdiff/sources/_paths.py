"""Preflight checks for exports that must leave the downloaded release intact."""
from pathlib import Path


def refuse_release_alias(release: str, *outputs: str) -> None:
    """Reject directory and member-file aliases before creating either output.

    A distinct directory may still contain links into a downloaded snapshot.
    Compare file identities as well as paths so hard links are covered too.
    """
    source = Path(release).resolve()
    protected = {(p.stat().st_dev, p.stat().st_ino)
                 for p in source.iterdir() if p.is_file()}
    written = ("model.safetensors", "config.json", "generation_config.json",
               "chat_template.jinja", "tokenizer_config.json", "tokenizer.json",
               "vocab.json", "merges.txt", "build.json")
    for output in outputs:
        target = Path(output)
        if target.resolve() == source:
            raise ValueError("output must not alias the input release: " + str(output))
        for name in written:
            path = target / name
            if path.is_file():
                st = path.stat()
                if (st.st_dev, st.st_ino) in protected:
                    raise ValueError("output file must not alias the input release: " + str(path))
