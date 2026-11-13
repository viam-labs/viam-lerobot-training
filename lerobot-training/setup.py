from setuptools import find_packages, setup

# Dependencies live in the training container (container/Dockerfile), so a job does not
# reinstall them on billed GPU time.
setup(name="lerobot-training", version="0.1.0", packages=find_packages(), install_requires=[])
