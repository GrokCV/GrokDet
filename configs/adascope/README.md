# DenseSIRST Dataset Preparation

AdaScope is developed on the **DenseSIRST infrared small-target dataset**.

The dataset does **not** need to be stored inside the GrokDet repository. Keeping datasets in a separate, shared directory is recommended. You only need to configure GrokDet with the correct dataset path.

## 1. Recommended Directory Layout

For example, the project and dataset may be stored separately:

```text
/path/to/projects/
└── GrokDet/

/path/to/datasets/
└── DenseSIRST/
    └── SIRSTdevkit/
        ├── PNGImages/
        │   └── *.png
        ├── Splits/
        │   ├── trainval_v2.txt
        │   └── test_v2.txt
        └── SIRST/
            ├── BBox/
            │   └── *.xml
            └── Cluster_relabel_graph_v2/
                └── *_with_clusters.xml
```

The dataset directory contains:

| Path | Description |
|---|---|
| `PNGImages/` | Infrared images in PNG format |
| `Splits/trainval_v2.txt` | Training and validation image IDs |
| `Splits/test_v2.txt` | Testing image IDs |
| `SIRST/BBox/` | Original single-target annotations in PASCAL VOC XML format |
| `SIRST/Cluster_relabel_graph_v2/` | Generated cluster-level XML annotations |

The important requirement is that the configured dataset root points to the correct location on your system.

---

## 2. Install the DenseSIRST Dataset Configuration

Download `densesirst.py` from:

```text
https://github.com/jtchen-ai/AdaScopeToolkit/tree/main/configs/_base_/datasets
```

Place it under:

```text
GrokDet/configs/_base_/datasets/densesirst.py
```

For example:

```bash
cd /path/to/GrokDet

mkdir -p configs/_base_/datasets

wget -O configs/_base_/datasets/densesirst.py \
  https://raw.githubusercontent.com/jtchen-ai/AdaScopeToolkit/main/configs/_base_/datasets/densesirst.py
```

### Configure the external dataset path

Open the downloaded configuration:

```bash
vim configs/_base_/datasets/densesirst.py
```

Set its dataset root to the actual location of `SIRSTdevkit`.

For example:

```python
DATA_ROOT = "/path/to/datasets/DenseSIRST/SIRSTdevkit/"
```

If the configuration uses the lowercase MMDetection-style variable name, update it instead:

```python
data_root = "/path/to/datasets/DenseSIRST/SIRSTdevkit/"
```

The trailing slash is recommended because dataset subdirectories may be constructed by concatenating paths.

A valid example is:

```python
data_root = "/mnt/datasets/DenseSIRST/SIRSTdevkit/"
```

Do not assume that the dataset is located at:

```text
GrokDet/data/DenseSIRST/
```

unless that is where you have actually placed it.

### Optional: use a symbolic link

If you prefer to keep the original relative path expected by the configuration, create a symbolic link from GrokDet to the external dataset:

```bash
cd /path/to/GrokDet

mkdir -p data

ln -s /path/to/datasets/DenseSIRST \
      data/DenseSIRST
```

This produces the following logical path without copying the dataset:

```text
GrokDet/data/DenseSIRST/SIRSTdevkit/
```

Either approach is valid:

1. Set `DATA_ROOT` or `data_root` to an absolute external path; or
2. Create a symbolic link under `GrokDet/data/`.

Using an absolute path is usually simpler and more explicit.

---

## 3. Install and Register the SIRST Dataset Class

Download the custom dataset class from:

```text
https://github.com/jtchen-ai/AdaScopeToolkit/blob/main/datasets/sirst_voc.py
```

Place it under:

```text
GrokDet/datasets/sirst_voc.py
```

For example:

```bash
cd /path/to/GrokDet

mkdir -p datasets

wget -O datasets/sirst_voc.py \
  https://raw.githubusercontent.com/jtchen-ai/AdaScopeToolkit/main/datasets/sirst_voc.py
```

The file defines the following dataset class:

```python
SIRSTVOCDetDataset
```

It reads:

- PNG images from `PNGImages/`;
- image IDs from the configured split file;
- single-instance annotations from `SIRST/BBox/`;
- the `Target` object category;
- bounding boxes stored in PASCAL VOC XML format.

### Register the dataset class

Make sure `datasets/sirst_voc.py` imports the GrokDet/MMDetection dataset registry:

```python
from mmdet.registry import DATASETS
```

Add the registration decorator above the class:

```python
@DATASETS.register_module()
class SIRSTVOCDetDataset(XMLDataset):
    """DenseSIRST dataset in PASCAL VOC format."""

    METAINFO = {
        "classes": ("Target",),
        "palette": [(106, 0, 228)],
    }
```

The relevant imports and class declaration should resemble:

```python
from mmdet.registry import DATASETS
from datasets.xml_style import XMLDataset


@DATASETS.register_module()
class SIRSTVOCDetDataset(XMLDataset):
    """DenseSIRST dataset in PASCAL VOC format."""

    METAINFO = {
        "classes": ("Target",),
        "palette": [(106, 0, 228)],
    }
```

Also import the class from `GrokDet/datasets/__init__.py`:

```python
from .sirst_voc import SIRSTVOCDetDataset
```

If `__all__` is defined, append the class name without removing existing entries:

```python
__all__ = [
    # Existing dataset classes...
    "SIRSTVOCDetDataset",
]
```

The module must be imported during startup; otherwise, the registration decorator will not be executed.

---

## 4. Install the Cluster-Annotation Conversion Scripts

AdaScope trains its cluster head and refiner using cluster-level annotations. A cluster annotation contains a bounding box enclosing a group of nearby small targets.

The conversion scripts are available at:

```text
https://github.com/jtchen-ai/AdaScopeToolkit/tree/main/dataset_converters
```

The directory contains:

```text
relabel_test_clusters_graph.py
build_cluster2_from_cluster1.py
```

Copy them into the GrokDet `tools/` directory:

```bash
cd /path/to/GrokDet

mkdir -p tools

wget -O tools/relabel_test_clusters_graph.py \
  https://raw.githubusercontent.com/jtchen-ai/AdaScopeToolkit/main/dataset_converters/relabel_test_clusters_graph.py

wget -O tools/build_cluster2_from_cluster1.py \
  https://raw.githubusercontent.com/jtchen-ai/AdaScopeToolkit/main/dataset_converters/build_cluster2_from_cluster1.py
```

The scripts can be stored in GrokDet even when the dataset itself is stored elsewhere.

---

## 5. Configure the Conversion Scripts

Before running the scripts, inspect their header and command-line arguments:

```bash
python tools/relabel_test_clusters_graph.py --help
python tools/build_cluster2_from_cluster1.py --help
```

Configure each script to use the external DenseSIRST location:

```text
/path/to/datasets/DenseSIRST/SIRSTdevkit/
```

Depending on how the scripts expose their settings, provide the dataset location through:

- command-line arguments;
- variables defined near the beginning of the script; or
- input and output directory arguments.

Do not rely on a hard-coded `GrokDet/data/` path unless you created the optional symbolic link described above.

---

## 6. Generate Cluster-Level Annotations

Run the scripts in the following order.

### 6.1 Generate graph-based clusters

The first script generates graph-based cluster annotations from the original single-instance XML files:

```bash
cd /path/to/GrokDet

python tools/relabel_test_clusters_graph.py
```

Its input annotations should come from:

```text
/path/to/datasets/DenseSIRST/SIRSTdevkit/SIRST/BBox/
```

The expected output directory is:

```text
/path/to/datasets/DenseSIRST/SIRSTdevkit/SIRST/Cluster_relabel_graph_v1/
```

### 6.2 Add singleton clusters

Next, supplement the initial cluster annotations with singleton clusters so that every target instance is covered:

```bash
python tools/build_cluster2_from_cluster1.py
```

The expected final output directory is:

```text
/path/to/datasets/DenseSIRST/SIRSTdevkit/SIRST/Cluster_relabel_graph_v2/
```

The overall conversion process is:

```text
SIRST/BBox/
    │
    └── relabel_test_clusters_graph.py
            │
            ▼
SIRST/Cluster_relabel_graph_v1/
    │
    └── build_cluster2_from_cluster1.py
            │
            ▼
SIRST/Cluster_relabel_graph_v2/
```

`Cluster_relabel_graph_v2` is the cluster-annotation directory referenced by the training configuration.

---

## 7. Final Project and Dataset Layout

The GrokDet source files and DenseSIRST data can remain in separate locations.

### GrokDet repository

```text
/path/to/GrokDet/
├── configs/
│   └── _base_/
│       └── datasets/
│           └── densesirst.py
├── datasets/
│   ├── __init__.py
│   └── sirst_voc.py
└── tools/
    ├── relabel_test_clusters_graph.py
    └── build_cluster2_from_cluster1.py
```

### External dataset directory

```text
/path/to/datasets/DenseSIRST/
└── SIRSTdevkit/
    ├── PNGImages/
    │   └── *.png
    ├── Splits/
    │   ├── trainval_v2.txt
    │   └── test_v2.txt
    └── SIRST/
        ├── BBox/
        │   └── *.xml
        ├── Cluster_relabel_graph_v1/
        │   └── *.xml
        └── Cluster_relabel_graph_v2/
            └── *_with_clusters.xml
```

Ensure that `densesirst.py` points to:

```text
/path/to/datasets/DenseSIRST/SIRSTdevkit/
```

rather than to the GrokDet repository root.

---

## 8. Verify the Setup

### Verify the dataset path

Run:

```bash
DATA_ROOT=/path/to/datasets/DenseSIRST/SIRSTdevkit

test -d "$DATA_ROOT/PNGImages" && echo "PNGImages: OK"
test -f "$DATA_ROOT/Splits/trainval_v2.txt" && echo "Training split: OK"
test -f "$DATA_ROOT/Splits/test_v2.txt" && echo "Test split: OK"
test -d "$DATA_ROOT/SIRST/BBox" && echo "Instance annotations: OK"
test -d "$DATA_ROOT/SIRST/Cluster_relabel_graph_v2" \
  && echo "Cluster annotations: OK"
```

### Verify dataset registration

From the GrokDet root, run:

```bash
python -c "
import datasets
from mmdet.registry import DATASETS
print(DATASETS.get('SIRSTVOCDetDataset'))
"
```

A successful setup should print the registered dataset class instead of `None`.

## Preparation Checklist

- [ ] DenseSIRST has been downloaded to an accessible directory.
- [ ] `PNGImages/` contains the infrared PNG images.
- [ ] `trainval_v2.txt` and `test_v2.txt` exist under `Splits/`.
- [ ] Original XML annotations exist under `SIRST/BBox/`.
- [ ] `densesirst.py` has been copied to `GrokDet/configs/_base_/datasets/`.
- [ ] `DATA_ROOT` or `data_root` points to the external `SIRSTdevkit/` directory.
- [ ] `sirst_voc.py` has been copied to `GrokDet/datasets/`.
- [ ] `SIRSTVOCDetDataset` has been registered and imported.
- [ ] Both cluster conversion scripts have been copied to `GrokDet/tools/`.
- [ ] The conversion scripts use the correct external dataset path.
- [ ] The conversion scripts have been run in the required order.
- [ ] `SIRST/Cluster_relabel_graph_v2/` contains the final cluster annotations.