# Week 1 Write-Up
12/6/26

This section of the project dealt with initial setup and scope declaration, data fetching and exploration, and setting up a baseline to compare later approaches against.

The data I'm using to begin training and testing models is the 28x28 version of MedMNIST's Pneumonia X-ray dataset. The dataset contains 5856 chest x-ray images, with three splits:
- Train: 4708 images, 74% positive
- Validation: 524 images, 74% positive
- Test: 624 images, 62% positive
The different balance between train/val and test datasets may be useful in the future to prove models aren't overfitting. Visual inspection of the image classes (individual examples and mean representation) are visually distinguishable, so vision models are expected do well.

As a baseline, I've set up a logistic classifier with C=1. This model scored 99.1% AUROC on the trainig and validation datasets, and 92.7% on the test dataset. In the future, any new model will need to at least outperform this metric to be effective.

In the next stretch, I'll plan to look into set up a rudimentary CNN with better classification peformance.
