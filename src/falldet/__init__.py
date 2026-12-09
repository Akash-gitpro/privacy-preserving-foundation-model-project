"""falldet: privacy-preserving, transformer-based fall detection.

Sub-packages
------------
data       dataset parsers, frame caching, clip windows, splits
models     VideoMAE backbone + LoRA wrapper
train      training loops (frozen-feature baseline, LoRA fine-tuning)
eval       metrics and cross-dataset evaluation
detect     turning per-clip probabilities into fall events
vision     camera input, YOLO-pose tracking, privacy filters, room zones
voice, severity, risk, alerts, dashboard
           later stages of the system (see docs/roadmap.md)
"""

__version__ = "0.1.0"
