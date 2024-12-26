# Overview
I have itergrated the SemCKD into our code low level frame. Original paper: https://arxiv.org/pdf/2012.03236v1

# Two important points:
1. Currently I modified it to support 2 modes: simple and original. The simple mode does not use the [AAEmbed](https://github.com/jmiravet/UoG_Pruning/blob/main/SOTAs/SemCKD/models/util.py#L172)
   which is the embedding that embeds the student features to teacher feature space and super expensive to use (at least to my machine), the original mode use it. Without using the AAEmbed, the features from teacher and student different layers cannot be aligined.
   But, a bad trained embedding maybe even worse than just using plain features.

   To use the simple mode, you can just add argument --simple and without it, you use the original mode.
   
2. The original adaptive_avg_pool2d are updated to [down_sampling](https://github.com/jmiravet/UoG_Pruning/blob/main/SOTAs/SemCKD/models/util.py#L76) by me for we are using 2D features while the original code uses 4D, and the current one is cheaper.
# To run
To simply run the this SOTA use the following cmd
```
python3 run_semckd.py --simple
```
