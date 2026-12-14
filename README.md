# gpubaton

A job queue for a workstation with one GPU. Training runs, renders, ComfyUI jobs and model servers take turns on the
card, so they don't run out of VRAM together.

```
gpubaton run --name "train lora" --vram 9000 -- python train.py
```

The command waits for its turn, waits until 9,000 MB is free, then runs. Its output and exit code come through.

- **No daemon.** Jobs coordinate through files in one folder. There is nothing to start or keep alive.
- **A crash can't block the queue.** The GPU is held by an OS file lock, which goes when the process goes.
- **Windows and Linux.** One Python file, standard library only, so it also imports in places like Blender's Python.
- **It only manages jobs that use it.** If something else fills the card, your job waits and `watch` tells you.

## Install

```
pip install gpubaton
```

Or copy [src/gpubaton.py](https://github.com/rocity/gpubaton/blob/main/src/gpubaton.py) into your project. It needs Python 3.10 or later. VRAM checks use
`nvidia-smi`. Without it, jobs still take turns, but nothing checks the VRAM.

## Use

From the command line:

```
$ gpubaton status
GPU 0: 8.1 of 10.0 GB used, 97% busy
running: train lora, 12m04s of about 40m00s | step 1210/4000 (2s ago)
queued: render intro (3m10s), upscale (45s)
```

From Python:

```python
import gpubaton

with gpubaton.slot("render intro", vram=2500, expect=300) as s:
    for i, frame in enumerate(frames):
        render(frame)
        s.note(f"frame {i}/{len(frames)}")
```

A job that starts other jobs doesn't deadlock. Inside a slot, further slots on the same card pass straight through,
in child processes too.

| Option | What it does |
|---|---|
| `--vram MB` | Wait until this much is free. Without it, the job starts as soon as it's its turn. |
| `--priority N` | Lower goes first. The default is 5. A running job is never interrupted. |
| `--expect S` | How long it should take, for `status` and `watch`. |
| `--model NAME` | Jobs with the same model run back to back, so it isn't reloaded each time. A job that has waited 10 minutes can't be skipped this way. |
| `--share MB`, `--light` | A job with `--share 2500` lets one `--light` job of up to 2,500 MB run beside it. |
| `--comfy` | The job runs in ComfyUI. Its models are unloaded afterwards, unless the next job uses the same `--model`. |
| `--device N` | Which card. Each has its own queue. The command sees only that card. |

`gpubaton watch` prints one line when a long job starts or ends, and a heartbeat every 10 minutes. It warns you when:

- a job runs far past `--expect`, or prints nothing for 10 minutes
- a job can't start because something outside the queue holds the VRAM
- the card is in use while the queue is empty

## Settings

| Variable | Default |
|---|---|
| `GPUBATON_DIR` | `%LOCALAPPDATA%\gpubaton`, or `~/.local/state/gpubaton`. Jobs share a queue when they share this folder, so point it at a common one if several users share the machine. |
| `GPUBATON_COMFY_URL` | `http://127.0.0.1:8188`. If you set it, any job that is short of VRAM first asks ComfyUI to unload its models. |
| `GPUBATON_OFF` | Set to 1 to skip the queue, for example in tests. |

## Limits

- It's for one machine. Use Slurm for a cluster.
- It doesn't pick a free card for you on a machine with several.
- It can't stop a job from using more VRAM than it asked for.
- Two threads in one process don't queue for each other.
- If you force-kill `gpubaton run` itself, the command it started can keep running without the lock. End the whole process
  tree: `taskkill /T /F` on Windows. On Linux, a normal `kill` stops both.

## Develop

```
uv sync
uv run pytest
uv run ruff check
```

The tests don't need a GPU. MIT licence.
