# **MambaOutRS: A Hybrid CNN-Fourier Architecture for Remote Sensing Image Classification**  
---

## 🔍 Overview

Recent advances in deep learning for vision have introduced **State Space Models (SSMs)** such as **Mamba**, celebrated for their linear scalability.  
However, adapting them to 2D vision tasks requires heavy architectural modifications.  

**MambaOutRS** rethinks the necessity of recurrent SSMs by:
- Leveraging **Gated CNN blocks** for local spatial feature extraction  
- Introducing a novel **Fourier Filter Gate (FFG)** to capture global frequency-domain context  
- Employing a **four-stage hierarchical backbone** for efficiency and scalability  

🚀 **Key results**:  
- Achieves **98.41% F1** on UC Merced and **95.99% F1** on AID  
- Outperforms larger Transformer/Mamba models with fewer parameters  
- Demonstrates the critical role of frequency-domain gating via ablation studies  

---
**Components**
- **Gated CNN Blocks** → capture local spatial dependencies  
- **Fourier Filter Gate (FFG)** → applies learnable frequency-wise filtering  
- **Hierarchical Backbone** → progressively downsamples while increasing channel depth  

---

## 📊 Datasets

MambaOutRS was evaluated on four widely-used remote sensing benchmarks:

| Dataset          | Source         | Classes | Resolution    | Channels |
|------------------|----------------|---------|--------------|----------|
| AID              | Google Earth   | 30      | 600×600      | RGB      |
| EuroSAT          | Sentinel-2     | 10      | 64×64        | 13-band / RGB |
| NWPU-RESISC45    | Google Earth   | 45      | 256×256      | RGB      |
| UC Merced (UCM)  | USGS Nat. Map  | 21      | 256×256      | RGB      |

---

## 🏆 Performance

| Method            | Params (M) | UC Merced F1 | AID F1 | RESISC45 F1 |
|-------------------|-----------:|-------------:|-------:|------------:|
| ResNet-101        | 42.6       | 92.12        | 90.81  | 92.56       |
| Swin-B            | 86.8       | 91.62        | 89.07  | 93.56       |
| RSMamba-H         | 33.1       | 95.25        | 92.63  | **95.18**   |
| **MambaOutRS-f**  | 6.1        | 98.10        | 90.60  | 90.60       |
| **MambaOutRS-k**  | 8.0        | 97.44        | 93.90  | 92.06       |
| **MambaOutRS-t**  | 24.0       | **98.41**    | **95.99** | 94.09   |

---
