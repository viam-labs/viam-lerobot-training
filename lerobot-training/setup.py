from setuptools import find_packages, setup

# Heavy dependencies live in the training container (container/Dockerfile), so a job does not
# reinstall them on billed GPU time. viam-training-kit is pure Python: listed here too, so older
# containers without it still run.
setup(name="lerobot-training", version="0.1.0", packages=find_packages(),
      install_requires=["viam-training-kit @ git+https://github.com/viam-devrel/viam-training-kit@126fbecb9aeff614f055c25901c7bb7172eb2966"])
