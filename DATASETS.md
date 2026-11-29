# Datasets

None of the datasets is redistributed here. Request each one from its authors and accept
its licence, then place it as shown below (paths are relative to the repository root).

## UTA-RLDD (drowsiness, 3 states)

R. Ghoddoosian, M. Galib, V. Athitsos. *A Realistic Dataset and Baseline Temporal Model
for Early Drowsiness Detection.* CVPR Workshops, 2019.

The dataset is distributed as five folds of 12 participants. The paper uses **Folds 1–4
(participants 1–48)**; Fold 5 was not downloaded because of storage limits (the four folds
alone take about 158 GB). Because the folds are fixed by the dataset authors, the subset
is not selected on any property of the data.

```
VibedNet/ViBED-Net/dataset_uta/archive/Fold1_part1/Fold1_part1/<participant>/{0,5,10}.<ext>
...                                    Fold4_part2/Fold4_part2/<participant>/{0,5,10}.<ext>
```
`0` = alert, `5` = low vigilance, `10` = drowsy. Running
`uta_workspace/uta-data-preprocess.ipynb` cuts every video into 10-second clips
(`dataset_uta/{Train,Validation}/{0,1,2}/sub_<id>_chunk_<n>.mp4`); `splits/uta_folds.csv`
lists every clip with its participant and fold.

## YawDD (yawning, 3 classes)

S. Abtahi, M. Omidyeganeh, S. Shirmohammadi, B. Hariri. *YawDD: A Yawning Detection
Dataset.* Proc. ACM Multimedia Systems, Singapore, 2014. **Non-commercial research use
only; this citation is required by the dataset licence.**

```
VibedNet/ViBED-Net/dataset_yawndd/archive/Mirror/...
```
Only the mirror-camera subset is used. The 13 videos labelled *TalkingYawning* are
excluded, leaving 306 videos of 90 subjects. A female and a male subject with the same
number are different people. Each video is cut into 4-s windows with a 2-s stride; windows
of *Yawning* videos without a yawn (maximum mouth aspect ratio below 0.50) are dropped,
giving 2,773 windows (`splits/yawdd_folds.csv`).

## DAiSEE (engagement, 4 levels)

A. Gupta, A. D'Cunha, K. Awasthi, V. Balasubramanian. *DAiSEE: Towards User Engagement
Recognition in the Wild.* arXiv:1609.01885, 2016.

```
VibedNet/DaiSEE/archive/DAiSEE/DataSet/{Train,Validation,Test}/<subject>/<video>/<clip>.avi
VibedNet/DaiSEE/archive/DAiSEE/Labels/{Train,Validation,Test}Labels.csv
```
Note that `DaiSEE/` sits **next to** `ViBED-Net/`, not inside it. The 7,919 original clips
with an engagement label are split by subject (`splits/daisee_split.csv`):
73 / 14 / 14 subjects for training / validation / testing.
