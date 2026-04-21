# Vir3D
## description
![Vir3D](figs/overview.jpg) 

## Getting Started
### dependencies
- Python 3.9.18
- Pytorch 1.13.1
- numpy 1.26.4
- pandas 2.2.3
- scanpy 1.9.1
- matplotlib 3.7.3

### How to run
If you want to manually setup Vir3D, we recommend you to use Anaconda to build the runtime environment. The ESMFold setup is based on the [official ESM repository](https://github.com/facebookresearch/esm).

#### Step 1: Clone this repository from Github.
```bash
git clone https://github.com/xingyili/Vir3D.git
cd Vir3D
```

#### Step 2: Predict protein structures using ESMFold.
```bash
python -m data.generate_features
```
You can customize the execution by modifying `configs/default.yaml`.
* **Change subtypes**: Change the subtype of Influenza A viruses (e.g., H3N2 or H5N1).
    ```yaml
    experiment:
      subtype: H3N2  # Options: [H3N2, H5N1]
    ```
* **Custom data paths**: Specify your own datasets or set to `null` to use default files.
    ```yaml
    experiment:
      HA_path: null  # Path to HA1 sequences (.csv)
      HI_path: null  # Path to HI assay data (.csv)
    ```

#### Step 3: Run Vir3D.
```bash
python main.py
```

