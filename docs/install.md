---
hide: [navigation, toc]
---

# Install

FockVMC requires **Python 3.12 or later**.

Clone the repository and install FockVMC in your Python environment.

```bash
git clone https://github.com/wsmxcz/FockVMC.git
cd FockVMC
python -m pip install .
```

Verify the installation and list the devices available to JAX.

```bash
python -c "import fvmc, jax; print(jax.devices())"
```
