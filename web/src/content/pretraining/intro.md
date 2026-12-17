## Pre-training: learning the age curve from scratch

During Pre-training, a model learns to estimate death probability from age alone, taking all
other variables out of consideration. Effects from other variables are then learned during
subsequent training. Pre-training is carried out once, and the same pre-trained model is next
used as the starting point for the other models (except CrossEnt, which starts from scratch).
