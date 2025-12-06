# Use GPU in Docker

![Docker GPU Docs](https://docs.docker.com/compose/how-tos/gpu-support/)

1. Follow the prerequisites to install the NVIDIA Container Toolkit:
   - [NVIDIA Container Toolkit Installation Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuration)
   - If you are using Windows, skill issue.
2. Run the container with GPU support:
   `sudo docker run -it --rm --gpus "device=0" -p 9001:9001 api:latest`
    - `-it`: Interactive terminal
    - `--rm`: Automatically remove the container when it exits, but not the image.
    - `--gpus "device=0"`: Allocate GPU device 0 to the container. You can specify multiple devices or use `all` to allocate all available GPUs.
    - `api:latest`: The name and tag of the Docker image to run.


Makefile utilities:

`docker-build`: Build the Docker image with GPU support.
`docker-run`: Run the Docker container with GPU support.