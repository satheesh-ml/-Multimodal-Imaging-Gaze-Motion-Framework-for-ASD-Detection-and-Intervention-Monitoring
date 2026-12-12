# -Multimodal-Imaging-Gaze-Motion-Framework-for-ASD-Detection-and-Intervention-Monitoring

Dataset: (1) ABIDE I+II; (2) Saliency4ASD (links above); (3) MMASD – 32 children, 1,315 therapy clips, privacy-preserving optical flow, 2D/3D skeletons, clinician scores (ADOS): https://sites.udel.edu/hci-lab/mmasd-project/
Workflow: Three modality streams → enhancement/harmonization → hybrid feature selection → tri-stream feature extraction → evidential fusion → hybrid-optimizer tuning → detection + uncertainty → intervention progress quantification → federated training + distillation for mobile/robot deployment → XAI + external validation.
Phase	Model(s)	Novel name
Image enhancement	DiffIR (MRI); flow/skeleton normalization (motion)	–
Feature selection (hybrid 2)	LassoNet + Top-k Sparse Autoencoder	LaSAE Selector
Feature extraction (hybrid 3)	HiMaX-ViL (MRI) + Brain Network Transformer (fMRI connectivity) + SkateFormer (skeleton motion)	TriStream-ASD Extractor (TSA-X)
Optimization (hybrid 2)	Artificial Lemming Algorithm + Walrus Optimization Algorithm	LemWal Optimizer (LWO)
Fusion + classifier (added)	Perceiver IO + evidential Mixture-of-Experts (Dempster–Shafer)	–
Intervention analysis (added)	Temporal Fusion Transformer (progress) + transfer-entropy/DTW (synchrony)	–
Deployment (added)	FedProx federated learning + distillation to MobileNetV4; conformal prediction	–
