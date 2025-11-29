import modal
from pathlib import Path

# ------------------------------------------------------------
# 1) Python dependencies (pip-only subset of your env)
# ------------------------------------------------------------

pip_deps = [
    "absl-py==2.3.1",
    "accelerate==1.9.0",
    "aiofiles==24.1.0",
    "annotated-types==0.7.0",
    "anyio==4.11.0",
    "bitsandbytes==0.46.1",
    "brotli==1.1.0",
    "certifi==2025.7.14",
    "charset-normalizer==3.4.2",
    "click==8.2.1",
    # FIX: install diffusers from GitHub instead of dev0 version
    "git+https://github.com/huggingface/diffusers.git@main",
    "fastapi==0.119.0",
    "ffmpy==0.6.3",
    "filelock==3.18.0",
    "fsspec==2025.7.0",
    "ftfy==6.3.1",
    "gitpython==3.1.45",
    "gradio==5.49.1",
    "gradio-client==1.13.3",
    "groovy==0.1.2",
    "grpcio==1.74.0",
    "httpcore==1.0.9",
    "httpx==0.28.1",
    "huggingface-hub==0.34.3",
    "idna==3.10",
    "imageio==2.37.0",
    "importlib-metadata==8.7.0",
    "jinja2==3.1.6",
    "lpips==0.1.4",
    "markdown==3.8.2",
    "markdown-it-py==4.0.0",
    "markupsafe==3.0.2",
    "mdurl==0.1.2",
    "mpmath==1.3.0",
    "networkx==3.4.2",
    "numpy==2.2.6",
    "nvidia-ml-py==13.580.82",
    "nvitop==1.5.3",
    "opencv-python==4.12.0.88",
    "orjson==3.11.3",
    "packaging==25.0",
    "pandas==2.3.3",
    "peft>=0.17.0",
    "pillow==11.3.0",
    "platformdirs==4.3.8",
    "protobuf==6.31.1",
    "psutil==7.0.0",
    "pydantic==2.11.7",
    "pydantic-core==2.33.2",
    "pydub==0.25.1",
    "pygments==2.19.2",
    "python-dateutil==2.9.0.post0",
    "python-multipart==0.0.20",
    "pytz==2025.2",
    "pyyaml==6.0.2",
    "regex==2024.11.6",
    "requests==2.32.4",
    "rich==14.2.0",
    "ruff==0.14.0",
    "safehttpx==0.1.6",
    "safetensors==0.5.3",
    "scipy==1.15.3",
    "sentencepiece==0.2.0",
    "sentry-sdk==2.34.0",
    "shellingham==1.5.4",
    "six==1.17.0",
    "smmap==5.0.2",
    "sniffio==1.3.1",
    "starlette==0.48.0",
    "sympy==1.14.0",
    "tensorboard==2.20.0",
    "tensorboard-data-server==0.7.2",
    "tokenizers==0.21.4",
    "tomlkit==0.13.3",
    "torch==2.7.1",
    "torchvision==0.22.1",
    "tqdm==4.67.1",
    "transformers==4.54.1",
    "triton==3.3.1",
    "typer==0.19.2",
    "typing-extensions==4.14.1",
    "typing-inspection==0.4.1",
    "tzdata==2025.2",
    "urllib3==2.5.0",
    "uvicorn==0.37.0",
    "wandb==0.21.0",
    "wcwidth==0.2.13",
    "websockets==15.0.1",
    "werkzeug==3.1.3",
    "zipp==3.23.0"
]


# ------------------------------------------------------------
# 2) Image with system-level replacements (apt) + pip deps
# ------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install(
        [
            "git",
            "gcc",
            "g++",
            "libgl1",
            "libglib2.0-0",
            "libsm6",
            "libxrender1",
            "libxext6",
            "libx11-6",
            "libxau6",
            "libxdmcp6",
            "tk",
            "sqlite3",
        ]
    )
    .pip_install(pip_deps)
    .add_local_dir(".", "/root/kontinuouskontext")   # your entire repo
)

# ------------------------------------------------------------
# 3) Volumes
# ------------------------------------------------------------

app = modal.App("kontinuouskontext", image=image)

dataset_vol = modal.Volume.from_name("kontinuouskontext", create_if_missing=True)
cache_vol = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)
vol_2 = modal.Volume.from_name("dataset", create_if_missing=True)

CACHE_DIR = Path("/cache")

# ------------------------------------------------------------
# 4) TRAINING FUNCTION
# ------------------------------------------------------------

@app.function(
    image=image,
    gpu="A100-80GB",
    volumes={"/root/data": dataset_vol, CACHE_DIR: cache_vol,"/root/data2": vol_2},
    env={
        "HF_HOME": "/cache",
        "HF_HUB_CACHE": "/cache",
    },
    timeout=60 * 60 * 24,
)
def run_training(script_name="test_ksliders.py"):
    import subprocess
    import sys
    import os

    code_dir = "/root/kontinuouskontext"

    env = os.environ.copy()
    env["PYTHONPATH"] = f"{code_dir}:{code_dir}/src"

    subprocess.run(
        [sys.executable, script_name],
        cwd=code_dir,
        env=env,
        check=True,
    )

# ------------------------------------------------------------
# 5) Local entrypoint
# ------------------------------------------------------------

@app.local_entrypoint()
def setup():
    print("Environment + volumes ready.")
