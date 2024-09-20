To Use the L_OBS code, plese check the following:

# 1. Create Hessian inverses
run
```
python3 generate-Hesian-Inv.py
```
The Hessians will be generated to a ResNet20 folder.

# 2. Prune the weights
run
```
python3 prune-weights.py
```
The pruned weights will be generated to same folder of Hessian inverses.

Start from 1 - pruned_rate = 10%, to 90% with every 5% as a save point.

# 3. validate the pruned model
run
```
python3 validate-ResNet.py
```
In Line 31, CR controls 1 - pruned_rate which is how much left after the pruning.
