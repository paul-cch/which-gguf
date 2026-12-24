# Run Pack of Pups from the Hugging Face cache

If Loyal’s unpacker stops at `FileNotFoundError` for `blobs/SHA256SUMS`, you can reuse your existing 16 GB download. Put a regular copy of the 6,003-byte `unpack.py` in a new directory and link the data into it. Keep the script unchanged. Loyal checks its checksum too.

The [helper](from_cache.py) makes that directory on Linux or macOS with Python 3.11 or later. It works offline and never runs the unpacker. **Expanding the model to BF16 still needs about 112 GB of free disk** on the output volume, in addition to the cached files. For llama.cpp, the [GGUF converter](README.md) reads the compressed weights directly.

## Check the snapshot

Save [from_cache.py](https://github.com/paul-cch/which-gguf/releases/download/pups-cache-v1.0/from_cache.py) in a working folder outside the cache. Use your actual snapshot path if you changed the default cache directory.

```sh
rev=0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66
snapshot="$HOME/.cache/huggingface/hub/models--LoyalAI--Pack-of-Pups/snapshots/$rev"
python3 -I -B from_cache.py "$snapshot"
```

By default the helper verifies the manifest and unpacker hashes, checks that all 149 listed files are present and checks their total size. It also checks free space on the proposed output disk. Add `--verify` to read all 16 GB and compare each file against Loyal’s SHA-256 manifest. This can take several minutes.

## Prepare the linked inputs

Choose two new directory names. Their parents must exist. Use `--output` to point the disk check at a different drive if necessary.

```sh
python3 -I -B from_cache.py "$snapshot" \
  --prepare ./pups-input --output ./Pack-of-Pups-bf16 --keep-free 5
```

1. The helper creates `pups-input` with a copy of the original script and 149 symbolic links. Those links point into the cache. Leave the snapshot in place and treat the linked files as read-only.
2. The helper prints the command to run Loyal’s unpacker when the output volume has 112 GB plus your chosen reserve in GiB. If space is short, it leaves the small input directory in place, exits with status 2 and omits the command. No BF16 output directory is created.
3. Before running that command, check disk space again and review [Loyal’s instructions and dependencies](https://huggingface.co/LoyalAI/Pack-of-Pups/tree/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66). Use an environment with PyTorch, NumPy and safetensors installed. The command uses isolated Python, so packages installed only in the user site directory will be unavailable. Loyal’s own checksum check still runs before conversion.

## Why the cache path fails

The [reported error](https://huggingface.co/LoyalAI/Pack-of-Pups/discussions/1) happens before the unpacker reads any weights. [Hugging Face snapshots](https://huggingface.co/docs/huggingface_hub/guides/manage-cache) normally contain links to files in a shared `blobs` directory. [Loyal’s script](https://huggingface.co/LoyalAI/Pack-of-Pups/blob/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66/unpack.py) uses `Path(__file__).resolve().parent` to locate the manifest. Following the link sends it into `blobs`. With a regular copy of the script, that expression resolves to `pups-input` and finds the manifest there.

On Linux we reproduced the missing manifest with the original path expression and ran the original `check()` function on a miniature snapshot with the same 149 paths. It rejected a wrong checksum and passed with matching checksums. The cache stayed unchanged. We checked the public metadata for all 149 paths and matched the 140 large-file hashes to the [published manifest](https://huggingface.co/LoyalAI/Pack-of-Pups/blob/0fd0bfd5114e9bb85a1423a2908c6eac22ccdc66/SHA256SUMS). We haven’t run the full BF16 expansion or tested macOS.
