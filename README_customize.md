
# Guildelines for Building RAGFlow with GPU Support

the correct high-level workflow for building the RAGFlow project with GPU support (based on the project structure and AGENTS.md). Here's a clarified breakdown with commands, assuming you're in the ragflow directory:

1. Set Up the Python Environment
This installs Python dependencies (including nltk and huggingface-hub needed for download_deps.py) into a virtual environment.

    ```bash
    uv sync --python 3.12 --all-extras
    ```

2. Download Dependencies
Runs the script to download all required files (e.g., NLTK data to nltk_data/, Hugging Face models to huggingface.co/, JARs, binaries, etc.) into the current directory.
Use --china-mirrors if behind a firewall: uv run [download_deps.py](http://_vscodecontentref_/3) --china-mirrors.

    ```bash
    uv run download_deps.py
    ```

3. Build the Dependency Image
Builds the infiniflow/ragflow_deps:latest image from Dockerfile.deps.
This image (FROM scratch) simply copies the downloaded files (e.g., huggingface.co/, nltk_data/) into its root filesystem for reuse in other builds.
It's a lightweight "cache" image to avoid re-downloading during subsequent builds.

    ```bash
    docker build --platform linux/amd64 -f Dockerfile.deps -t infiniflow/ragflow_deps:latest .
    ```

4. Build the Ray GPU Worker Image
Builds the GPU-enabled Ray worker image.

    ```bash
    docker build --platform linux/amd64  -f Dockerfile.ray_gpu_worker -t edgen/ragflow_ray_gpu_worker:latest .
    ```

It mounts files from infiniflow/ragflow_deps:latest (e.g., models from /huggingface.co) and copies them into the image without re-downloading.
This image is ready for deployment in a Ray cluster for GPU-accelerated tasks.
Additional Notes
Order Matters: Steps 1-3 must be done first to populate the deps image. The Ray GPU worker build depends on it.
Full Stack Deployment: For the complete RAGFlow setup, use Docker Compose after building: cd docker && docker compose -f docker-compose.yml up -d (this likely includes the deps and worker images).
Caching: Docker layer caching will speed up rebuilds if dependencies haven't changed.
Verification: After building, you can inspect the deps image with docker run --rm infiniflow/ragflow_deps:latest ls -la / to confirm files are present.
Errors?: If builds fail (e.g., due to network issues), ensure downloads completed in step 2. The deps image build is quick since it's just copying files.
If you're running this on macOS or need to adjust for mirrors, let me know for more tailored commands!