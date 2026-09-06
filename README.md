# synapse

AST-driven dependency tracer and token calculator for AI-assisted coding workflows.

Instead of dumping entire folders into an LLM's context window, `synapse` walks
your codebase's actual import graph and extracts only the files transitively
relevant to the one you're working on — with token counts so you know exactly
what you're spending.

## Usage

```
synapse map .                          # scan a repo, show structural summary
synapse pack path/to/file.py           # extract dependency chain, print to stdout
synapse pack file.py --depth 3 --budget 8000
synapse pack file.py --output clipboard
synapse pack file.py --output file --out-file context.txt
```

## Install (editable, for development)

```
pip install -e .
```
