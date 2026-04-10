Suspicious Activity Detection using CNN-LSTM
A deep learning project that classifies short video clips as Normal or Suspicious activity using a hybrid CNN-LSTM architecture built with PyTorch.

What this project does
Given a video clip, the model watches it and outputs a probability of suspicious activity. It was built as a final assignment for a Neural Networks course.
Example:

Input: a 3-second video of someone punching
Output: Suspicious (probability: 0.99)


Architecture
Video clip (variable length)
    ↓
Sample 16 frames uniformly
    ↓
Each frame: ResNet18 CNN (pretrained on ImageNet)
    → outputs 512 visual features per frame
    ↓
16 feature vectors fed into LSTM (hidden size 256)
    → learns motion patterns across time
    ↓
Final hidden state → Linear layer → Sigmoid
    → single probability (0 = Normal, 1 = Suspicious)
ComponentDetailCNN backboneResNet18 pretrained on ImageNetTemporal modelLSTM, hidden size 256Input size16 frames × 112 × 112 × 3 (RGB)OutputBinary probability via SigmoidFrameworkPyTorch

Dataset
UCF50 — University of Central Florida action recognition benchmark
50 action categories, real-world videos. We use 11 classes relabelled for binary classification.
LabelClasses0 — NormalWalkingWithDog, JumpRope, Biking, PushUps, TennisSwing, Skiing, VolleyballSpiking1 — SuspiciousPunch, Nunchucks, PullUps, RockClimbingIndoor
Dataset stats after filtering:
SplitSamplesTotal videos1,527Training1,221 (80%)Validation306 (20%)

Download UCF50: https://www.crcv.ucf.edu/data/UCF50.rar (~6.5 GB)

How to run
This project runs on Google Colab (GPU required).

Open colab.research.google.com
File → Upload notebook → select suspicious_activity_detection.ipynb
Runtime → Change runtime type → T4 GPU
Runtime → Run all

The notebook will automatically download the dataset, extract frames, train the model and evaluate it. Total runtime: ~20–25 minutes.